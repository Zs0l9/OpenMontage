"""MediaPipe compatibility helpers shared by face_tracker and eye_enhance.

MediaPipe 0.10.30 and later (including 1.x) removed the legacy
``mp.solutions`` API (``face_detection`` / ``face_mesh``). The replacement is
the Tasks API (``FaceDetector`` / ``FaceLandmarker``), which needs a model
file. Versions that still ship ``mp.solutions`` pin ``numpy<2``, so on a
current environment the Tasks API is the only working path.

Models are downloaded once from Google's official MediaPipe model bucket and
cached in ``~/.openmontage/mediapipe_models`` (override with
``OPENMONTAGE_MEDIAPIPE_MODEL_DIR``).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

FACE_DETECTOR_MODEL = (
    "blaze_face_short_range.tflite",
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite",
)
FACE_LANDMARKER_MODEL = (
    "face_landmarker.task",
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task",
)


class MediaPipeModelUnavailable(RuntimeError):
    """The Tasks model file is not cached and could not be downloaded."""


def has_legacy_solution(mp: Any, name: str) -> bool:
    """True when ``mp.solutions.<name>`` exists (MediaPipe <= 0.10.21)."""
    solutions = getattr(mp, "solutions", None)
    return solutions is not None and hasattr(solutions, name)


def model_dir() -> Path:
    override = os.environ.get("OPENMONTAGE_MEDIAPIPE_MODEL_DIR")
    if override:
        return Path(override).expanduser()
    return Path.home() / ".openmontage" / "mediapipe_models"


def ensure_model(model: tuple[str, str], timeout: float = 60.0) -> Path:
    """Return the cached model path, downloading it on first use."""
    filename, url = model
    path = model_dir() / filename
    if path.is_file() and path.stat().st_size > 0:
        return path

    import requests

    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        if not response.content:
            raise MediaPipeModelUnavailable(f"Empty download from {url}")
        partial.write_bytes(response.content)
        partial.replace(path)
    except MediaPipeModelUnavailable:
        raise
    except Exception as exc:  # network, HTTP, or filesystem failure
        raise MediaPipeModelUnavailable(
            f"Could not download MediaPipe model {filename} from {url}: {exc}"
        ) from exc
    finally:
        if partial.exists():
            partial.unlink()
    return path


def base_options(model: tuple[str, str]) -> Any:
    """BaseOptions loading the model from bytes (avoids non-ASCII path issues)."""
    from mediapipe.tasks import python as mp_tasks

    return mp_tasks.BaseOptions(model_asset_buffer=ensure_model(model).read_bytes())
