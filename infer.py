#!/usr/bin/env python3
"""Run one local inference through the production TensorRT configuration."""

from __future__ import annotations

import argparse
import json
import logging
import time

from runtime import create_model
from runtime_config import Settings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("prompt")
    parser.add_argument("--confidence", type=float, default=0.5)
    arguments = parser.parse_args()
    if not 0 <= arguments.confidence <= 1:
        parser.error("--confidence must be between 0 and 1")

    logging.basicConfig(
        level="INFO", format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    model = create_model(Settings.from_env(), confidence=arguments.confidence)
    started = time.perf_counter()
    result = model.predict(arguments.image, arguments.prompt, return_timing=True)
    result["timing_ms"]["total"] = (time.perf_counter() - started) * 1000
    print(
        json.dumps(
            {
                "count": len(result["scores"]),
                "scores": [float(score) for score in result["scores"]],
                "boxes_xyxy": result["boxes"].round(3).tolist(),
                "timing_ms": result["timing_ms"],
                "providers": model.all_active_providers,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
