"""Regression: face_tracker and eye_enhance on MediaPipe without ``mp.solutions``.

Bug: both tools called ``mp.solutions.face_detection`` / ``mp.solutions.face_mesh``,
which MediaPipe removed in 0.10.30. With a current mediapipe installed the tools
reported AVAILABLE and then crashed with AttributeError. They now use the Tasks
API when the legacy API is missing, and fall back to OpenCV when the Tasks model
cannot be fetched.
"""

from types import SimpleNamespace

import pytest

from tools.analysis import _mediapipe_tasks as mpt


class _FailingGet:
    def __call__(self, *args, **kwargs):
        raise OSError("network disabled in test")


def test_has_legacy_solution():
    legacy = SimpleNamespace(solutions=SimpleNamespace(face_detection=object()))
    assert mpt.has_legacy_solution(legacy, "face_detection")
    assert not mpt.has_legacy_solution(legacy, "face_mesh")
    assert not mpt.has_legacy_solution(SimpleNamespace(), "face_detection")


def test_ensure_model_uses_cache_without_network(tmp_path, monkeypatch):
    requests = pytest.importorskip("requests")
    monkeypatch.setenv("OPENMONTAGE_MEDIAPIPE_MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(requests, "get", _FailingGet())
    cached = tmp_path / "model.tflite"
    cached.write_bytes(b"weights")

    assert mpt.ensure_model(("model.tflite", "https://example.invalid/m")) == cached


def test_ensure_model_download_failure_raises_and_leaves_no_file(tmp_path, monkeypatch):
    requests = pytest.importorskip("requests")
    monkeypatch.setenv("OPENMONTAGE_MEDIAPIPE_MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(requests, "get", _FailingGet())

    with pytest.raises(mpt.MediaPipeModelUnavailable):
        mpt.ensure_model(("model.tflite", "https://example.invalid/m"))
    assert list(tmp_path.iterdir()) == []


def _write_test_video(path, frames=3):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for _ in range(frames):
        writer.write(np.full((48, 64, 3), 128, dtype=np.uint8))
    writer.release()


def test_face_tracker_falls_back_to_opencv_when_model_unavailable(tmp_path, monkeypatch):
    pytest.importorskip("mediapipe")
    from tools.analysis import face_tracker

    def unavailable(_model):
        raise mpt.MediaPipeModelUnavailable("offline")

    monkeypatch.setattr(face_tracker, "has_legacy_solution", lambda *_: False)
    monkeypatch.setattr(face_tracker, "base_options", unavailable)
    # Stub the Haar path: OpenCV 5 dropped CascadeClassifier, and this test
    # covers the fallback wiring, not the Haar detector itself.
    monkeypatch.setattr(
        face_tracker.FaceTracker,
        "_track_opencv",
        lambda self, *_: {
            "video_width": 64, "video_height": 48, "fps": 10.0, "duration_seconds": 0.3,
            "frame_count": 2, "face_detected_count": 0, "faces": [],
        },
    )
    video = tmp_path / "in.mp4"
    _write_test_video(video)

    result = face_tracker.FaceTracker().execute(
        {"input_path": str(video), "output_path": str(tmp_path / "faces.json")}
    )

    assert result.success, result.error
    assert result.data["method"] == "opencv_haar"
    assert result.data["fallback_reason"] == "offline"


def test_eye_enhance_accepts_plain_landmark_sequence():
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    from tools.enhancement.eye_enhance import EyeEnhance

    # Tasks FaceLandmarker returns a plain list of 478 normalized points.
    landmarks = [SimpleNamespace(x=0.5, y=0.5) for _ in range(478)]
    landmarks[33] = SimpleNamespace(x=0.3, y=0.4)
    landmarks[133] = SimpleNamespace(x=0.4, y=0.45)
    frame = np.full((100, 100, 3), 100, dtype=np.uint8)

    out = EyeEnhance()._apply_eye_enhancements(
        frame, landmarks, 100, 100, ["dark_circles", "brighten_eyes"], 0.4, 0.3, 0.3
    )

    assert out.shape == frame.shape
