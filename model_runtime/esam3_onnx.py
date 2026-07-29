"""EfficientSAM3 — fully ONNX runtime. No PyTorch.

Self-contained deployment: the ONNX graphs and BPE vocabulary live in the
sibling models directory.
Runtime deps: onnxruntime, numpy, Pillow, opencv-python, ftfy, regex.
Optional NVIDIA acceleration: onnxruntime-ep-tensorrt.

    from esam3_onnx import ESAM3
    m = ESAM3()                                  # loads the 3 onnx graphs
    out = m.predict("image.jpg", "dog")
    out["masks"]   # [N,H,W] bool
    out["scores"]  # [N]
    out["boxes"]   # [N,4] xyxy in original-image pixels
"""
import importlib
import os, sys, time
import numpy as np
import onnxruntime as ort
from PIL import Image
import cv2

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_MODELS = os.environ.get("MODEL_DIR", os.path.join(_ROOT, "models"))
sys.path.insert(0, _HERE)
from esam3_tokenizer import Tokenizer

RES = 1008
DEFAULT_BPE = os.path.join(_MODELS, "bpe_simple_vocab_16e6.txt.gz")


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def preprocess_image(image):
    """Apply the model's batch-1 image preprocessing."""
    if isinstance(image, (str, os.PathLike)):
        with Image.open(image) as opened:
            image = opened.convert("RGB")
    else:
        image = image.convert("RGB")
    W, H = image.size
    arr = image.resize((RES, RES), Image.BILINEAR)
    arr = np.asarray(arr, dtype=np.float32) / 127.5 - 1.0
    arr = arr.transpose(2, 0, 1)[None]
    return np.ascontiguousarray(arr), (W, H)


_CPU = "CPUExecutionProvider"
_TRT_PLUGIN_MODULE = "onnxruntime_ep_tensorrt"
_TRT_PLUGIN_REGISTRATION = "esam3_tensorrt_plugin"
_trt_plugin_registered = False


def _tensorrt_options(cache_dir):
    return {
        "trt_fp16_enable": True,                     # NVIDIA Tensor Cores
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": cache_dir,
    }


def _plugin_tensorrt_options(cache_dir):
    return {key: str(value).lower() for key, value in _tensorrt_options(cache_dir).items()}


def _add_tensorrt_plugin(session_options, cache_dir, verbose=True, required=False):
    """Register and attach the standalone TensorRT plugin EP, if installed."""
    global _trt_plugin_registered

    try:
        plugin = importlib.import_module(_TRT_PLUGIN_MODULE)
    except ImportError:
        if required and verbose:
            print("[ESAM3] 'onnxruntime-ep-tensorrt' is not installed; "
                  "trying the built-in TensorRT EP.")
        return False

    needed_ort = ("register_execution_provider_library", "get_ep_devices")
    needed_plugin = ("get_library_path", "get_ep_names")
    if (not all(hasattr(ort, name) for name in needed_ort)
            or not all(hasattr(plugin, name) for name in needed_plugin)
            or not hasattr(session_options, "add_provider_for_devices")):
        if verbose:
            print("[ESAM3] TensorRT plugin found, but its ONNX Runtime plugin API "
                  "is incompatible; trying the built-in TensorRT EP.")
        return False

    try:
        if not _trt_plugin_registered:
            ort.register_execution_provider_library(
                _TRT_PLUGIN_REGISTRATION, plugin.get_library_path())
            _trt_plugin_registered = True

        all_devices = ort.get_ep_devices()
        devices = []
        for ep_name in plugin.get_ep_names():
            devices = [device for device in all_devices if device.ep_name == ep_name]
            if devices:
                break
        if not devices:
            if verbose:
                print("[ESAM3] TensorRT plugin registered but found no compatible "
                      "NVIDIA device; trying another provider.")
            return False

        session_options.add_provider_for_devices(
            devices, _plugin_tensorrt_options(cache_dir))
        # Providers are appended in priority order. Keep unsupported TensorRT
        # nodes on the GPU where possible, with CPU as the final safe fallback.
        if "CUDAExecutionProvider" in ort.get_available_providers():
            session_options.add_provider("CUDAExecutionProvider", {})
        session_options.add_provider(_CPU, {})
        return True
    except Exception as exc:
        if verbose:
            print(f"[ESAM3] TensorRT plugin could not be enabled ({exc}); "
                  "trying the built-in TensorRT EP.")
        return False


def resolve_providers(device="auto", cache_dir=None, verbose=True):
    """Map a friendly device name to an ONNX Runtime provider list.

    device: "auto" | "cpu" | "cuda" (=gpu) | "tensorrt" (=trt, for Jetson/Orin)
            | "openvino" (=ov, for Intel NUC) | "openvino:GPU" | "openvino:NPU"
    Missing providers fall back gracefully to CPU (with a warning).
    """
    avail = set(ort.get_available_providers())
    dev = (device or "auto").lower()
    ov_type = "CPU"                                  # OpenVINO sub-device
    if dev.startswith("openvino:") or dev.startswith("ov:"):
        dev, ov_type = "openvino", device.split(":", 1)[1].upper()

    cache_dir = cache_dir or os.path.join(_HERE, ".trt_cache")
    trt = ("TensorrtExecutionProvider", _tensorrt_options(cache_dir))
    cuda = "CUDAExecutionProvider"
    ov = ("OpenVINOExecutionProvider", {"device_type": ov_type})

    def want(name):
        if name in avail:
            return True
        if verbose:
            print(f"[ESAM3] '{name}' not available in this onnxruntime build — falling back.")
        return False

    if dev == "auto":
        chain = []
        if "TensorrtExecutionProvider" in avail: chain.append(trt)
        if "CUDAExecutionProvider" in avail: chain.append(cuda)
        if not chain and "OpenVINOExecutionProvider" in avail: chain.append(ov)
        return chain + [_CPU]
    if dev == "cpu":
        return [_CPU]
    if dev in ("cuda", "gpu"):
        return ([cuda, _CPU] if want("CUDAExecutionProvider") else [_CPU])
    if dev in ("tensorrt", "trt"):
        chain = []
        if want("TensorrtExecutionProvider"): chain.append(trt)
        if "CUDAExecutionProvider" in avail: chain.append(cuda)   # TRT falls back to CUDA
        return chain + [_CPU]
    if dev in ("openvino", "ov"):                    # Intel NUC (x86 CPU / iGPU / NPU)
        return ([ov, _CPU] if want("OpenVINOExecutionProvider") else [_CPU])
    if dev in ("xnnpack", "arm"):                    # ARM CPU (e.g. Jetson Orin CPU-only)
        return (["XnnpackExecutionProvider", _CPU]
                if want("XnnpackExecutionProvider") else [_CPU])
    if verbose:
        print(f"[ESAM3] unknown device '{device}', using CPU.")
    return [_CPU]


class ESAM3:
    def __init__(self, encoder=None, text=None, grounding=None, bpe=DEFAULT_BPE,
                 context_length=16, conf=0.5, device="auto", providers=None,
                 cache_dir=None, verbose=True, intra_op_threads=None,
                 inter_op_threads=None):
        encoder = encoder or os.path.join(_MODELS, "esam3_encoder.onnx")
        text = text or os.path.join(_MODELS, "esam3_text.onnx")
        grounding = grounding or os.path.join(_MODELS, "esam3_grounding.onnx")
        cache_dir = cache_dir or os.path.join(_HERE, ".trt_cache")

        def session_options(graph_name):
            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if intra_op_threads is not None:
                options.intra_op_num_threads = intra_op_threads
            if inter_op_threads is not None:
                options.inter_op_num_threads = inter_op_threads
            if graph_name == "text":
                options.add_free_dimension_override_by_name("b", 1)
            return options

        # A plugin EP is attached through SessionOptions. An explicit provider
        # list always wins, preserving the standard ONNX Runtime escape hatch.
        dev = (device or "auto").lower()
        use_plugin = providers is None and (dev == "auto" or dev in ("tensorrt", "trt"))
        options = {
            name: session_options(name)
            for name in ("encoder", "text", "grounding")
        }
        plugin_added = use_plugin and all(
            _add_tensorrt_plugin(
                option,
                cache_dir,
                verbose=verbose,
                required=dev in ("tensorrt", "trt"),
            )
            for option in options.values()
        )

        if not plugin_added:
            providers = providers or resolve_providers(
                device, cache_dir=cache_dir, verbose=verbose)

        def session_args(graph_name):
            args = {"sess_options": options[graph_name]}
            if not plugin_added:
                args["providers"] = (
                    providers[graph_name]
                    if isinstance(providers, dict)
                    else providers
                )
            return args

        self.enc = ort.InferenceSession(encoder, **session_args("encoder"))
        self.txt = ort.InferenceSession(text, **session_args("text"))
        self.grd = ort.InferenceSession(grounding, **session_args("grounding"))
        self.active_providers = self.enc.get_providers()
        self.all_active_providers = {
            "encoder": self.enc.get_providers(),
            "text": self.txt.get_providers(),
            "grounding": self.grd.get_providers(),
        }
        if verbose:
            print("[ESAM3] active providers:", self.active_providers)
        self.tok = Tokenizer(bpe, context_length=context_length)
        self.conf = conf
        self.grd_in = [i.name for i in self.grd.get_inputs()]

    # ---- preprocessing: resize 1008x1008, normalize to [-1,1], CHW ----
    def preprocess(self, image):
        return preprocess_image(image)

    def set_image(self, image):
        """Run the (heavy) image encoder once and cache it. Reused across prompts."""
        img, (W, H) = self.preprocess(image)
        self._enc_out = self.enc.run(None, {"image": img})          # fpn0..2, pos0..2
        self._wh = (W, H)
        return self

    def predict_text(self, prompt, return_timing=False):
        """Run text encoder + decoder on the cached image (fast — no re-encode)."""
        if getattr(self, "_enc_out", None) is None:
            raise RuntimeError("call set_image(...) before predict_text(...)")
        enc_out, (W, H) = self._enc_out, self._wh
        t = {}

        tokens = self.tok(prompt)                                    # [1,ctx] int64
        t0 = time.time()
        lang_mask, lang_feat, lang_embed = self.txt.run(None, {"tokens": tokens})
        t["text"] = time.time() - t0

        feed = dict(zip(["fpn0", "fpn1", "fpn2", "pos0", "pos1", "pos2"], enc_out))
        feed["lang_feat"], feed["lang_mask"], feed["lang_embed"] = lang_feat, lang_mask, lang_embed
        feed = {k: feed[k] for k in self.grd_in}
        t0 = time.time()
        pred_boxes, pred_logits, pred_masks, presence = self.grd.run(None, feed)
        t["grounding"] = time.time() - t0

        # ---- postprocess (numpy) ----
        probs = (_sigmoid(pred_logits) * _sigmoid(presence)[:, None]).squeeze(-1).squeeze(0)  # [Nq]
        keep = probs > self.conf
        scores = probs[keep]
        boxes_cx = pred_boxes[0][keep]                              # [N,4] cxcywh (norm)
        masks_logit = pred_masks[0][keep]                          # [N,288,288]

        # cxcywh -> xyxy, scale to original image
        cx, cy, w, h = boxes_cx.T
        boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)
        boxes = boxes * np.array([W, H, W, H], dtype=np.float32)

        # resize mask logits to (H,W), sigmoid, threshold 0.5
        masks = np.zeros((len(masks_logit), H, W), dtype=bool)
        for i, ml in enumerate(masks_logit):
            up = cv2.resize(ml, (W, H), interpolation=cv2.INTER_LINEAR)
            masks[i] = _sigmoid(up) > 0.5

        out = {"masks": masks, "scores": scores, "boxes": boxes}
        if return_timing:
            t["total"] = sum(t.values())
            out["timing_ms"] = {k: v * 1000 for k, v in t.items()}
        return out

    def predict(self, image, prompt, return_timing=False):
        """One-shot: encode image + run prompt."""
        self.set_image(image)
        return self.predict_text(prompt, return_timing)


if __name__ == "__main__":
    prompt = sys.argv[1] if len(sys.argv) > 1 else "dog"
    sample = "/input/sample.jpg"
    m = ESAM3()
    m.predict(sample, prompt)                                       # warmup
    out = m.predict(sample, prompt, return_timing=True)
    print(f"prompt: '{prompt}'")
    print(f"masks found: {len(out['scores'])}")
    print(f"scores: {np.round(out['scores'], 4).tolist()}")
    print(f"boxes (xyxy): {np.round(out['boxes'], 1).tolist()}")
    print("timing (ms):", {k: round(v) for k, v in out["timing_ms"].items()})
    total = sum(os.path.getsize(os.path.join(_MODELS, f)) for f in
                ["esam3_encoder.onnx", "esam3_text.onnx", "esam3_grounding.onnx",
                 "esam3_grounding.onnx.data"] if os.path.exists(os.path.join(_MODELS, f)))
    print(f"total onnx size: {total/1e6:.0f} MB")
