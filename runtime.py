"""Jetson adapter around the bundled model_runtime/esam3_onnx.py implementation."""

from __future__ import annotations

import logging

from esam3_onnx import ESAM3
from runtime_config import GRAPH_NAMES, Settings, execution_providers

LOGGER = logging.getLogger(__name__)


def create_model(settings: Settings, confidence: float = 0.5) -> ESAM3:
    settings.validate_original_models()
    settings.create_cache_dirs()
    providers = {name: execution_providers(settings, name) for name in GRAPH_NAMES}
    model = ESAM3(
        encoder=str(settings.model_path("encoder")),
        text=str(settings.model_path("text")),
        grounding=str(settings.model_path("grounding")),
        bpe=str(settings.bpe_path()),
        conf=confidence,
        providers=providers,
        cache_dir=str(settings.ort_cache_dir),
        verbose=True,
        intra_op_threads=settings.intra_op_threads,
        inter_op_threads=settings.inter_op_threads,
    )
    if settings.require_tensorrt:
        missing = [
            name
            for name, active in model.all_active_providers.items()
            if "TensorrtExecutionProvider" not in active
        ]
        if missing:
            raise RuntimeError(
                "TensorRT was not activated for graph(s): " + ", ".join(missing)
            )
    LOGGER.info(
        "model loaded precision=%s providers=%s",
        settings.precision,
        model.all_active_providers,
    )
    return model
