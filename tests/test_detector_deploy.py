import numpy as np
import pytest

from chakora.detection.deploy import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    latency_summary,
    normalise,
    preprocess,
    soft_argmax_np,
    time_call,
)


def test_normalise_matches_the_formula_exactly():
    img = np.random.default_rng(0).integers(0, 256, (7, 9, 3), dtype=np.uint8)
    rgb = img[..., ::-1].astype(np.float32) / 255.0
    expected = ((rgb - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)
    got = normalise(img)
    assert got.dtype == np.float32 and got.shape == (3, 7, 9)
    np.testing.assert_array_equal(got, expected)


def test_preprocess_gives_the_training_input_size():
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    assert preprocess(frame, 0.5).shape == (1, 3, 544, 960)


def test_soft_argmax_finds_a_sharp_peak_at_the_cell_centre():
    logits = np.full((1, 2, 10, 12), -50.0, dtype=np.float32)
    logits[0, 0, 3, 7] = 50.0
    logits[0, 1, 9, 0] = 50.0
    corners, peak = soft_argmax_np(logits, stride=4)
    np.testing.assert_allclose(corners[0], [[4 * 7.5, 4 * 3.5], [4 * 0.5, 4 * 9.5]], atol=1e-6)
    np.testing.assert_allclose(peak, 1.0, atol=1e-6)


def test_soft_argmax_agrees_with_the_model():
    torch = pytest.importorskip("torch")
    from chakora.detection.model import soft_argmax

    logits = np.random.default_rng(1).normal(0.0, 3.0, (2, 4, 17, 30)).astype(np.float32)
    ref, prob = soft_argmax(torch.from_numpy(logits))
    corners, peak = soft_argmax_np(logits)
    np.testing.assert_allclose(corners, ref.numpy(), atol=1e-3)
    np.testing.assert_allclose(peak, prob.flatten(2).amax(-1).numpy(), rtol=1e-4)


def test_latency_summary_and_timing():
    s = latency_summary(np.array([1.0, 2.0, 3.0, 4.0, 100.0]))
    assert s["median_ms"] == 3.0 and s["n"] == 5
    assert s["fps"] == pytest.approx(1000.0 / 3.0)
    calls = []
    ms = time_call(lambda: calls.append(1), n=4, warmup=2)
    assert ms.shape == (4,) and len(calls) == 6 and (ms >= 0).all()


@pytest.fixture
def exported(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from chakora.detection.deploy import export_onnx
    from chakora.detection.model import CornerNet

    torch.manual_seed(0)
    model = CornerNet(pretrained=False, width=16).eval()
    path = export_onnx(model, tmp_path / "net.onnx", 64, 96)
    x = np.random.default_rng(2).normal(size=(2, 3, 64, 96)).astype(np.float32)
    with torch.no_grad():
        ref = model(torch.from_numpy(x))["coords"].numpy()
    return path, x, ref, tmp_path


def test_onnx_export_matches_pytorch(exported):
    from chakora.detection.deploy import OnnxCornerDetector

    path, x, ref, _ = exported
    det = OnnxCornerDetector(path, ["CPUExecutionProvider"])
    corners, peak = det(x)  # batch of 2 through the dynamic batch axis
    assert corners.shape == (2, 4, 2) and peak.shape == (2, 4)
    np.testing.assert_allclose(corners, ref, atol=1e-3)


def test_int8_quantization_runs_and_keeps_the_output_shape(exported):
    from chakora.detection.deploy import OnnxCornerDetector, quantize_int8

    path, x, _, tmp_path = exported
    calib = (x[i : i + 1] for i in range(2))
    int8 = quantize_int8(path, tmp_path / "net_int8.onnx", calib)
    corners, _ = OnnxCornerDetector(int8, ["CPUExecutionProvider"])(x)
    assert corners.shape == (2, 4, 2) and np.isfinite(corners).all()
    with pytest.raises(ValueError):
        quantize_int8(path, tmp_path / "bad.onnx", calib, method="median")
