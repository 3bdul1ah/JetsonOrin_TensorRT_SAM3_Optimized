"""Validated runtime configuration for the Jetson ONNX Runtime deployment."""

from __future__ import annotations

import hashlib
import json
import os
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

MODEL_FILES = (
    "esam3_encoder.onnx",
    "esam3_text.onnx",
    "esam3_grounding.onnx",
)
MODEL_AUX_FILES = ("esam3_grounding.onnx.data",)
BPE_FILE = "bpe_simple_vocab_16e6.txt.gz"
PRECISIONS = {"fp32", "fp16", "int8"}
GRAPH_NAMES = ("encoder", "text", "grounding")


def env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean, got {value!r}")


def env_int(name: str, default: int, minimum: int = 0) -> int:
    value = int(os.getenv(name, str(default)))
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class Settings:
    precision: str
    model_dir: Path
    engine_cache_root: Path
    auto_build_engines: bool
    auto_calibrate_int8: bool
    require_tensorrt: bool
    allow_cpu_fallback: bool
    trt_max_workspace_size: int
    trt_builder_optimization_level: int
    trt_min_subgraph_size: int
    trt_detailed_build_log: bool
    cuda_gpu_mem_limit: int
    intra_op_threads: int
    inter_op_threads: int
    max_upload_mb: int

    @classmethod
    def from_env(cls) -> "Settings":
        precision = os.getenv("ESAM3_PRECISION", "fp16").strip().lower()
        if precision not in PRECISIONS:
            raise ValueError(
                f"ESAM3_PRECISION must be one of {sorted(PRECISIONS)}, got {precision!r}"
            )
        optimization_level = env_int("TRT_BUILDER_OPTIMIZATION_LEVEL", 3)
        if optimization_level > 5:
            raise ValueError("TRT_BUILDER_OPTIMIZATION_LEVEL must be between 0 and 5")
        return cls(
            precision=precision,
            model_dir=Path(os.getenv("MODEL_DIR", "/models")).resolve(),
            engine_cache_root=Path(
                os.getenv("ENGINE_CACHE_ROOT", "/engines")
            ).resolve(),
            auto_build_engines=env_bool("AUTO_BUILD_ENGINES", True),
            auto_calibrate_int8=env_bool("AUTO_CALIBRATE_INT8", False),
            require_tensorrt=env_bool("REQUIRE_TENSORRT", True),
            allow_cpu_fallback=env_bool("ALLOW_CPU_FALLBACK", True),
            trt_max_workspace_size=env_int(
                "TRT_MAX_WORKSPACE_SIZE", 1_073_741_824, minimum=1
            ),
            trt_builder_optimization_level=optimization_level,
            trt_min_subgraph_size=env_int(
                "TRT_MIN_SUBGRAPH_SIZE", 1, minimum=1
            ),
            trt_detailed_build_log=env_bool("TRT_DETAILED_BUILD_LOG", False),
            cuda_gpu_mem_limit=env_int("CUDA_GPU_MEM_LIMIT", 0),
            intra_op_threads=env_int("ORT_INTRA_OP_THREADS", 2, minimum=1),
            inter_op_threads=env_int("ORT_INTER_OP_THREADS", 1, minimum=1),
            max_upload_mb=env_int("MAX_UPLOAD_MB", 20, minimum=1),
        )

    @property
    def precision_root(self) -> Path:
        return self.engine_cache_root / self.precision

    @property
    def ort_cache_dir(self) -> Path:
        return self.precision_root / "ort_cache"

    @property
    def timing_cache_dir(self) -> Path:
        return self.precision_root / "timing_cache"

    @property
    def timing_cache_path(self) -> Path:
        return self.timing_cache_dir / "tensorrt.timing"

    @property
    def int8_model_dir(self) -> Path:
        return self.engine_cache_root / "int8" / "qdq_models"

    @property
    def runtime_model_dir(self) -> Path:
        return self.int8_model_dir if self.precision == "int8" else self.model_dir

    @property
    def manifest_path(self) -> Path:
        return self.precision_root / "engine_manifest.json"

    @property
    def build_lock_path(self) -> Path:
        return self.precision_root / ".engine-build.lock"

    @property
    def quantization_manifest_path(self) -> Path:
        return self.int8_model_dir / "quantization_manifest.json"

    def model_path(self, name: str) -> Path:
        path = self.runtime_model_dir / f"esam3_{name}.onnx"
        if not path.is_file():
            raise FileNotFoundError(f"required model is missing: {path}")
        return path

    def bpe_path(self) -> Path:
        path = self.model_dir / BPE_FILE
        if not path.is_file():
            raise FileNotFoundError(f"required tokenizer vocabulary is missing: {path}")
        return path

    def original_model_paths(self) -> list[Path]:
        paths = [self.model_dir / name for name in MODEL_FILES]
        paths.extend(
            path for name in MODEL_AUX_FILES if (path := self.model_dir / name).exists()
        )
        return paths

    def runtime_model_paths(self) -> list[Path]:
        paths = [self.runtime_model_dir / name for name in MODEL_FILES]
        paths.extend(
            sorted(self.runtime_model_dir.glob("*.onnx.data"))
            + sorted(self.runtime_model_dir.glob("*.data"))
        )
        return list(dict.fromkeys(paths))

    def validate_original_models(self) -> None:
        missing = [
            str(path)
            for path in [
                *(self.model_dir / name for name in MODEL_FILES),
                self.model_dir / BPE_FILE,
            ]
            if not path.is_file()
        ]
        if missing:
            raise FileNotFoundError("missing mounted model files: " + ", ".join(missing))

    def create_cache_dirs(self) -> None:
        self.ort_cache_dir.mkdir(parents=True, exist_ok=True)
        self.timing_cache_dir.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(paths: Iterable[Path]) -> dict[str, str]:
    return {
        path.name: sha256_file(path)
        for path in sorted(paths)
        if path.is_file()
    }


def read_text_if_present(path: str) -> str:
    try:
        return Path(path).read_text(errors="replace").replace("\x00", "").strip()
    except OSError:
        return "unavailable"


def runtime_identity() -> dict[str, object]:
    import onnxruntime as ort

    try:
        import tensorrt as trt

        trt_version = trt.__version__
    except (ImportError, AttributeError):
        trt_version = "unavailable"

    return {
        "architecture": platform.machine(),
        "platform": platform.platform(),
        "jetson_model": read_text_if_present("/proc/device-tree/model"),
        "l4t_release": read_text_if_present("/etc/nv_tegra_release"),
        "onnxruntime": ort.__version__,
        "tensorrt": trt_version,
        "providers": ort.get_available_providers(),
    }


def engine_manifest(settings: Settings) -> dict[str, object]:
    return {
        "schema": 1,
        "precision": settings.precision,
        "models": fingerprint(settings.runtime_model_paths()),
        "runtime": runtime_identity(),
        "options": {
            "workspace": settings.trt_max_workspace_size,
            "builder_optimization_level": settings.trt_builder_optimization_level,
            "min_subgraph_size": settings.trt_min_subgraph_size,
        },
    }


def int8_models_are_current(settings: Settings) -> bool:
    manifest = load_json(settings.quantization_manifest_path)
    quantized_files = manifest.get("quantized_files", []) if manifest else []
    required_models = [settings.int8_model_dir / name for name in MODEL_FILES]
    return bool(
        manifest
        and manifest.get("schema") == 2
        and manifest.get("source_models")
        == fingerprint(settings.original_model_paths())
        and all(path.is_file() for path in required_models)
        and isinstance(quantized_files, list)
        and quantized_files
        and all(
            isinstance(name, str)
            and Path(name).name == name
            and (settings.int8_model_dir / name).is_file()
            for name in quantized_files
        )
    )


def load_json(path: Path) -> dict[str, object] | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def validate_platform(settings: Settings, allow_non_jetson: bool = False) -> None:
    import onnxruntime as ort

    machine = platform.machine().lower()
    if not allow_non_jetson and machine not in {"aarch64", "arm64"}:
        raise RuntimeError(f"this image is ARM64-only; detected {machine}")
    providers = ort.get_available_providers()
    if settings.require_tensorrt and "TensorrtExecutionProvider" not in providers:
        raise RuntimeError(
            "TensorrtExecutionProvider is unavailable; installed providers: "
            + ", ".join(providers)
        )
    if "CUDAExecutionProvider" not in providers:
        raise RuntimeError(
            "CUDAExecutionProvider is unavailable; verify the NVIDIA runtime and "
            "JetPack-compatible ONNX Runtime wheel"
        )


def provider_options(settings: Settings, graph_name: str) -> dict[str, object]:
    fp16 = settings.precision in {"fp16", "int8"}
    int8 = settings.precision == "int8"
    return {
        "device_id": 0,
        "trt_fp16_enable": fp16,
        "trt_int8_enable": int8,
        "trt_engine_cache_enable": True,
        "trt_engine_cache_path": str(settings.ort_cache_dir),
        "trt_engine_cache_prefix": f"esam3_{graph_name}_{settings.precision}",
        "trt_timing_cache_enable": True,
        "trt_timing_cache_path": str(settings.timing_cache_path),
        "trt_max_workspace_size": settings.trt_max_workspace_size,
        "trt_builder_optimization_level": settings.trt_builder_optimization_level,
        "trt_min_subgraph_size": settings.trt_min_subgraph_size,
        "trt_force_sequential_engine_build": True,
        "trt_context_memory_sharing_enable": True,
        "trt_layer_norm_fp32_fallback": fp16,
        "trt_detailed_build_log_enable": settings.trt_detailed_build_log,
    }


def execution_providers(settings: Settings, graph_name: str) -> list[object]:
    providers: list[object] = [
        ("TensorrtExecutionProvider", provider_options(settings, graph_name))
    ]
    cuda_options: dict[str, object] = {"device_id": 0}
    if settings.cuda_gpu_mem_limit:
        cuda_options["gpu_mem_limit"] = settings.cuda_gpu_mem_limit
    providers.append(("CUDAExecutionProvider", cuda_options))
    if settings.allow_cpu_fallback:
        providers.append("CPUExecutionProvider")
    return providers


if __name__ == "__main__":
    settings = Settings.from_env()
    settings.validate_original_models()
    validate_platform(
        settings, allow_non_jetson=env_bool("ALLOW_NON_JETSON", False)
    )
    print(json.dumps(runtime_identity(), indent=2, sort_keys=True))
