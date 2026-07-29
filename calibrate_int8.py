#!/usr/bin/env python3
"""Create calibrated QDQ INT8 ONNX graphs for the three-stage ESAM3 pipeline."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import logging
import os
import shutil
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)

from esam3_onnx import preprocess_image
from esam3_tokenizer import Tokenizer
from runtime_config import (
    Settings,
    fingerprint,
    int8_models_are_current,
    write_json_atomic,
)

LOGGER = logging.getLogger("int8-calibration")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
QUANTIZED_OPS = ["Conv", "MatMul", "Gemm"]
DEFAULT_CALIBRATION_PROMPTS = ("dog", "person", "vehicle")


def calibration_providers() -> list[str]:
    available = ort.get_available_providers()
    providers = []
    if "CUDAExecutionProvider" in available:
        providers.append("CUDAExecutionProvider")
    providers.append("CPUExecutionProvider")
    return providers


def calibration_images(directory: Path, limit: int) -> list[Path]:
    images = [
        path
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ][:limit]
    if not images:
        raise FileNotFoundError(
            f"no calibration images found in {directory}; add representative images"
        )
    return images


class IteratorReader(CalibrationDataReader):
    def __init__(self) -> None:
        self._iterator: Iterator[dict[str, np.ndarray]] | None = None

    def samples(self) -> Iterator[dict[str, np.ndarray]]:
        raise NotImplementedError

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._iterator is None:
            self._iterator = iter(self.samples())
        return next(self._iterator, None)

    def rewind(self) -> None:
        self._iterator = None


class EncoderReader(IteratorReader):
    def __init__(self, images: list[Path]):
        super().__init__()
        self.images = images

    def samples(self) -> Iterator[dict[str, np.ndarray]]:
        for image in self.images:
            array, _ = preprocess_image(image)
            yield {"image": array}


class TextReader(IteratorReader):
    def __init__(self, tokenizer: Tokenizer, prompts: list[str]):
        super().__init__()
        self.tokenizer = tokenizer
        self.prompts = prompts

    def samples(self) -> Iterator[dict[str, np.ndarray]]:
        for prompt in self.prompts:
            yield {"tokens": self.tokenizer(prompt)}


class GroundingReader(IteratorReader):
    def __init__(
        self,
        settings: Settings,
        tokenizer: Tokenizer,
        images: list[Path],
        prompts: list[str],
    ):
        super().__init__()
        providers = calibration_providers()
        options = ort.SessionOptions()
        options.intra_op_num_threads = settings.intra_op_threads
        self.encoder = ort.InferenceSession(
            str(settings.model_dir / "esam3_encoder.onnx"),
            sess_options=options,
            providers=providers,
        )
        text_options = ort.SessionOptions()
        text_options.intra_op_num_threads = settings.intra_op_threads
        text_options.add_free_dimension_override_by_name("b", 1)
        self.text = ort.InferenceSession(
            str(settings.model_dir / "esam3_text.onnx"),
            sess_options=text_options,
            providers=providers,
        )
        self.tokenizer = tokenizer
        self.images = images
        self.prompts = prompts

    def samples(self) -> Iterator[dict[str, np.ndarray]]:
        count = max(len(self.images), len(self.prompts))
        for index in range(count):
            image, _ = preprocess_image(self.images[index % len(self.images)])
            encoder_outputs = self.encoder.run(None, {"image": image})
            text_outputs = self.text.run(
                None,
                {"tokens": self.tokenizer(self.prompts[index % len(self.prompts)])},
            )
            language_mask, language_features, language_embedding = text_outputs
            yield {
                "fpn0": encoder_outputs[0],
                "fpn1": encoder_outputs[1],
                "fpn2": encoder_outputs[2],
                "pos0": encoder_outputs[3],
                "pos1": encoder_outputs[4],
                "pos2": encoder_outputs[5],
                "lang_feat": language_features,
                "lang_mask": language_mask,
                "lang_embed": language_embedding,
            }


def quantize_graph(source: Path, destination: Path, reader: CalibrationDataReader) -> None:
    LOGGER.info("quantizing %s", source.name)
    quantize_static(
        model_input=str(source),
        model_output=str(destination),
        calibration_data_reader=reader,
        calibrate_method=CalibrationMethod.MinMax,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=QUANTIZED_OPS,
        per_channel=True,
        use_external_data_format=True,
        calibration_providers=calibration_providers(),
        extra_options={
            "ActivationSymmetric": True,
            "WeightSymmetric": True,
            "DedicatedQDQPair": True,
        },
    )


def publish_directory(staging: Path, target: Path) -> None:
    """Atomically publish a completed calibration directory with rollback."""
    backup = target.with_name(f".{target.name}.backup")
    if not target.exists() and backup.exists():
        os.replace(backup, target)
    if backup.exists():
        shutil.rmtree(backup)
    if target.exists():
        os.replace(target, backup)
    try:
        os.replace(staging, target)
    except Exception:
        if not target.exists() and backup.exists():
            os.replace(backup, target)
        raise
    else:
        shutil.rmtree(backup, ignore_errors=True)


def run(
    settings: Settings,
    sample_limit: int,
    image_dir: Path,
    prompts: list[str],
    if_needed: bool,
) -> None:
    settings.validate_original_models()
    if if_needed and int8_models_are_current(settings):
        LOGGER.info("INT8 QDQ models are current")
        return

    images = calibration_images(image_dir, sample_limit)
    prompts = [prompt.strip() for prompt in prompts if prompt.strip()][:sample_limit]
    if not prompts:
        raise ValueError("at least one non-empty --prompt is required")

    tokenizer = Tokenizer(str(settings.bpe_path()), context_length=16)
    target = settings.int8_model_dir
    lock_path = settings.engine_cache_root / "int8" / ".calibration.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if if_needed and int8_models_are_current(settings):
            LOGGER.info("INT8 QDQ models are current")
            return

        staging = target.with_name(f".{target.name}.tmp-{os.getpid()}")
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)

        temporary_root = settings.engine_cache_root / ".tmp"
        temporary_root.mkdir(parents=True, exist_ok=True)
        os.environ["TMPDIR"] = str(temporary_root)

        try:
            quantize_graph(
                settings.model_dir / "esam3_encoder.onnx",
                staging / "esam3_encoder.onnx",
                EncoderReader(images),
            )
            quantize_graph(
                settings.model_dir / "esam3_text.onnx",
                staging / "esam3_text.onnx",
                TextReader(tokenizer, prompts),
            )
            quantize_graph(
                settings.model_dir / "esam3_grounding.onnx",
                staging / "esam3_grounding.onnx",
                GroundingReader(settings, tokenizer, images, prompts),
            )

            manifest = {
                "schema": 2,
                "format": "QDQ",
                "activation_type": "QInt8",
                "weight_type": "QInt8",
                "operators": QUANTIZED_OPS,
                "source_models": fingerprint(settings.original_model_paths()),
                "quantized_files": sorted(
                    path.name for path in staging.iterdir() if path.is_file()
                ),
                "calibration_images": [
                    str(path.relative_to(image_dir)) for path in images
                ],
                "calibration_prompts_sha256": hashlib.sha256(
                    json.dumps(prompts, ensure_ascii=False).encode("utf-8")
                ).hexdigest(),
                "sample_limit": sample_limit,
                "onnxruntime": ort.__version__,
            }
            write_json_atomic(staging / "quantization_manifest.json", manifest)
            publish_directory(staging, target)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise

        LOGGER.info("INT8 QDQ models written to %s", target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--samples",
        type=int,
        default=20,
        help="maximum representative images and prompts",
    )
    parser.add_argument(
        "--images",
        type=Path,
        default=Path("/calibration/images"),
        help="directory containing direct representative image inputs",
    )
    parser.add_argument(
        "--prompt",
        action="append",
        help="direct representative text input; repeat for multiple prompts",
    )
    parser.add_argument(
        "--if-needed",
        action="store_true",
        help="skip calibration when source-model hashes are current",
    )
    arguments = parser.parse_args()
    if arguments.samples < 1:
        parser.error("--samples must be >= 1")
    logging.basicConfig(
        level="INFO", format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    run(
        Settings.from_env(),
        arguments.samples,
        arguments.images,
        arguments.prompt or list(DEFAULT_CALIBRATION_PROMPTS),
        arguments.if_needed,
    )


if __name__ == "__main__":
    main()
