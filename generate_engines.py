#!/usr/bin/env python3
"""Build and validate ONNX Runtime TensorRT engine caches on the target Jetson."""

from __future__ import annotations

import argparse
import fcntl
import logging
import shutil
import time
from pathlib import Path

from runtime import create_model
from runtime_config import (
    GRAPH_NAMES,
    Settings,
    engine_manifest,
    int8_models_are_current,
    load_json,
    validate_platform,
    write_json_atomic,
)

LOGGER = logging.getLogger("engine-builder")


def engine_files(settings: Settings, graph_name: str | None = None) -> list[Path]:
    files = sorted(settings.ort_cache_dir.rglob("*.engine"))
    if graph_name is None:
        return files
    prefix = f"esam3_{graph_name}_{settings.precision}"
    return [path for path in files if prefix in path.name]


def missing_engine_graphs(settings: Settings) -> list[str]:
    return [name for name in GRAPH_NAMES if not engine_files(settings, name)]


def cache_is_current(settings: Settings, expected: dict[str, object]) -> bool:
    return (
        load_json(settings.manifest_path) == expected
        and not missing_engine_graphs(settings)
    )


def clear_ort_cache(settings: Settings) -> None:
    cache = settings.ort_cache_dir
    if cache.exists():
        shutil.rmtree(cache)
    cache.mkdir(parents=True, exist_ok=True)


def build(settings: Settings, if_needed: bool, image: Path, prompt: str) -> None:
    settings.validate_original_models()
    if not image.is_file():
        raise FileNotFoundError(f"engine warmup image is missing: {image}")
    prompt = prompt.strip()
    if not prompt:
        raise ValueError("engine warmup prompt must not be empty")
    validate_platform(settings)
    if settings.precision == "int8" and not int8_models_are_current(settings):
        raise RuntimeError(
            "INT8 QDQ models are missing or stale. Run `entrypoint.sh "
            "calibrate-int8` with representative images before generating engines."
        )
    settings.create_cache_dirs()
    settings.build_lock_path.parent.mkdir(parents=True, exist_ok=True)

    with settings.build_lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        expected = engine_manifest(settings)
        if if_needed and cache_is_current(settings, expected):
            LOGGER.info(
                "TensorRT cache is current precision=%s engines=%d",
                settings.precision,
                len(engine_files(settings)),
            )
            return

        LOGGER.info("building TensorRT engines precision=%s", settings.precision)
        settings.manifest_path.unlink(missing_ok=True)
        clear_ort_cache(settings)
        model = create_model(settings)
        started = time.perf_counter()
        output = model.predict(image, prompt, return_timing=True)
        output["timing_ms"]["total"] = (time.perf_counter() - started) * 1000
        built = engine_files(settings)
        missing = missing_engine_graphs(settings)
        if missing:
            raise RuntimeError(
                "TensorRT created no engine cache for graph(s): "
                + ", ".join(missing)
                + ". Inspect provider logs for CUDA/CPU fallback."
            )
        write_json_atomic(settings.manifest_path, expected)
        LOGGER.info(
            "TensorRT build complete engines=%d warmup_total_ms=%.1f",
            len(built),
            output["timing_ms"]["total"],
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--if-needed", action="store_true", help="skip a current, non-empty cache"
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=Path("/input/sample.jpg"),
        help="direct batch-1 image input used to build and warm the engines",
    )
    parser.add_argument(
        "--prompt",
        default="dog",
        help="direct text input used to build and warm the engines",
    )
    arguments = parser.parse_args()
    logging.basicConfig(
        level="INFO", format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    build(Settings.from_env(), arguments.if_needed, arguments.image, arguments.prompt)


if __name__ == "__main__":
    main()
