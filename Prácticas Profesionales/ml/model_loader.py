from pathlib import Path
import logging

import joblib

logger = logging.getLogger(__name__)


def load_model_if_exists(model_path: Path):
    if not model_path.exists():
        logger.warning("No se encontró el artefacto del modelo: %s", model_path)
        return None

    try:
        artifact = joblib.load(model_path)
    except Exception:
        logger.exception("No fue posible cargar el artefacto del modelo: %s", model_path)
        return None

    if not isinstance(artifact, dict) or artifact.get("model") is None:
        logger.error("El artefacto del modelo no tiene la estructura esperada: %s", model_path)
        return None

    return artifact
