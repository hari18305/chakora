"""Running the corner detector outside PyTorch: ONNX export, ONNX Runtime inference, INT8.

The ONNX graph holds only the network, image to heatmap logits. The soft-argmax that turns
heatmaps into sub-pixel corners runs here, on the host, with float64 sums. Two reasons:

- Quantization. INT8 is meant for the convolutions. The soft-argmax is a softmax over about
  33,000 cells followed by an expectation; quantizing those steps would round the very
  probabilities the sub-pixel position is averaged from. Keeping them out of the graph keeps
  the quantizer away from them without naming nodes by hand.
- Cost. Four heatmaps of 136 x 240 cells take under a millisecond in NumPy.

Everything except export_onnx works without torch, so a deployed pipeline needs only NumPy,
OpenCV and ONNX Runtime. Coordinates are in network-input pixels, pixel centres at +0.5, as in
detection/model.py; divide by the export scale for full-resolution pixels.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

from chakora.detection.export import downscale_frame

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
STRIDE = 4  # heatmap cells per input pixel; must match detection/model.py
INPUT_NAME, OUTPUT_NAME = "image", "logits"


# uint8 value -> normalised float32, one column per BGR channel. A table lookup gives exactly
# the same numbers as (v / 255 - mean) / std in float32 at under half the cost.
_NORMALISE_LUT = ((np.arange(256, dtype=np.float32)[:, None] / np.float32(255.0) - IMAGENET_MEAN[::-1])
                  / IMAGENET_STD[::-1])


def normalise(img_bgr: np.ndarray) -> np.ndarray:
    """uint8 BGR (H, W, 3) -> float32 RGB (3, H, W), normalised with the ImageNet mean and std."""
    img_bgr = np.asarray(img_bgr)
    out = np.empty((3, *img_bgr.shape[:2]), dtype=np.float32)
    for c in range(3):  # BGR channel c becomes RGB plane 2 - c
        out[2 - c] = _NORMALISE_LUT[:, c][img_bgr[..., c]]
    return out


def preprocess(frame_bgr: np.ndarray, scale: float) -> np.ndarray:
    """A full-resolution camera frame -> the network input (1, 3, H, W), exactly as in training:
    area downscale, zero-pad right and bottom to a multiple of 32, normalise."""
    small, _ = downscale_frame(frame_bgr, np.zeros((4, 2)), scale)
    return normalise(small)[None]


def soft_argmax_np(logits: np.ndarray, stride: int = STRIDE) -> tuple[np.ndarray, np.ndarray]:
    """Heatmap logits (B, K, h, w) -> (corners (B, K, 2) in input pixels, peak probability (B, K)).

    The same expectation as model.soft_argmax. The exponentials are float32 and every sum is
    float64, which agrees with an all-float64 version to about 1e-6 px at a third of the cost.
    The peak probability is the confidence the no-runway threshold in detection/evaluate.py uses.
    """
    logits = np.asarray(logits, dtype=np.float32)
    b, k, h, w = logits.shape
    flat = logits.reshape(b, k, h * w)
    e = np.exp(flat - flat.max(axis=-1, keepdims=True)).reshape(b, k, h, w)  # the peak cell has e = 1
    total = e.sum(axis=(2, 3), dtype=np.float64)
    x = e.sum(axis=2, dtype=np.float64) @ ((np.arange(w) + 0.5) * stride)
    y = e.sum(axis=3, dtype=np.float64) @ ((np.arange(h) + 0.5) * stride)
    return np.stack([x, y], axis=-1) / total[..., None], 1.0 / total


def export_onnx(model, path: str | Path, height: int, width: int, opset: int = 17) -> Path:
    """Write model (a CornerNet) to ONNX: input "image" (B, 3, height, width) float32, output
    "logits" (B, 4, height/4, width/4). Batch is dynamic; the image size is fixed, as in training.

    Uses the TorchScript-based exporter. The newer torch.export-based one needs the onnxscript
    package and gives the same graph for a plain CNN like this.
    """
    import warnings

    import torch
    from torch import nn

    class LogitsOnly(nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, x):
            return self.net(x)["logits"]

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wrapper = LogitsOnly(model).eval()
    dummy = torch.zeros(1, 3, height, width)
    with warnings.catch_warnings(), torch.no_grad():
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(wrapper, (dummy,), str(path), input_names=[INPUT_NAME], output_names=[OUTPUT_NAME],
                          dynamic_axes={INPUT_NAME: {0: "batch"}, OUTPUT_NAME: {0: "batch"}},
                          opset_version=opset, dynamo=False)
    return path


class OnnxCornerDetector:
    """An exported detector in ONNX Runtime. providers defaults to CUDA when available, else CPU."""

    def __init__(self, path: str | Path, providers: list[str] | None = None, threads: int | None = None):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            opts.intra_op_num_threads = threads
        # By default ONNX Runtime's worker threads keep spinning after each run, which takes CPU
        # from the stages after it (preprocessing, pose). In a sequential pipeline that cost is
        # real, so spinning is off.
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        if providers is None:
            available = ort.get_available_providers()
            providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in available]
        self.session = ort.InferenceSession(str(path), opts, providers=providers)

    @property
    def providers(self) -> list[str]:
        return self.session.get_providers()

    def logits(self, x: np.ndarray) -> np.ndarray:
        return self.session.run([OUTPUT_NAME], {INPUT_NAME: np.ascontiguousarray(x, dtype=np.float32)})[0]

    def __call__(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """x (B, 3, H, W) preprocessed -> (corners (B, 4, 2) input pixels, peak (B, 4))."""
        return soft_argmax_np(self.logits(x))


def quantize_int8(fp32_path: str | Path, int8_path: str | Path, calibration: Iterable[np.ndarray],
                  method: str = "minmax", per_channel: bool = True) -> Path:
    """Static INT8 quantization (QDQ format) of an exported detector.

    calibration yields preprocessed inputs (1, 3, H, W) from the TRAIN split; the activation
    ranges are fitted to them. Weights are quantized per output channel, activations per tensor.
    method is "minmax", "percentile" or "entropy".
    """
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    methods = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
               "entropy": CalibrationMethod.Entropy}
    if method not in methods:
        raise ValueError(f"method must be one of {sorted(methods)}, got {method!r}")

    class Reader(CalibrationDataReader):
        def __init__(self, inputs):
            self.it = iter(inputs)

        def get_next(self):
            x = next(self.it, None)
            return None if x is None else {INPUT_NAME: np.ascontiguousarray(x, dtype=np.float32)}

    int8_path = Path(int8_path)
    quantize_static(str(fp32_path), str(int8_path), Reader(calibration), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=per_channel,
                    calibrate_method=methods[method])
    return int8_path


def time_call(fn: Callable[[], object], n: int, warmup: int = 5) -> np.ndarray:
    """Wall-clock milliseconds for n calls of fn, after warmup untimed calls."""
    for _ in range(warmup):
        fn()
    ms = np.empty(n)
    for i in range(n):
        t0 = time.perf_counter()
        fn()
        ms[i] = (time.perf_counter() - t0) * 1000.0
    return ms


def latency_summary(ms: np.ndarray) -> dict:
    """Median, 95th percentile and mean in milliseconds, and the frame rate at the median."""
    ms = np.asarray(ms, dtype=np.float64)
    median = float(np.median(ms))
    return {"n": int(ms.size), "median_ms": median, "p95_ms": float(np.percentile(ms, 95)),
            "mean_ms": float(ms.mean()), "fps": 1000.0 / median if median > 0 else float("inf")}
