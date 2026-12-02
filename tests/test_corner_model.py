import numpy as np
import pytest

torch = pytest.importorskip("torch")

from torch.utils.data import DataLoader  # noqa: E402

from chakora.detection.metrics import corner_errors, summarize  # noqa: E402
from chakora.detection.model import CornerNet, corner_loss, gaussian_targets, soft_argmax  # noqa: E402
from chakora.detection.train import (  # noqa: E402
    TrainConfig,
    build_optimizer,
    evaluate,
    lr_factor,
    train_one_epoch,
)


def test_soft_argmax_of_a_sharp_peak_is_the_cell_centre():
    logits = torch.full((1, 4, 8, 10), -50.0)
    logits[0, :, 5, 3] = 50.0  # row 5, column 3
    coords, prob = soft_argmax(logits)
    torch.testing.assert_close(coords[0], torch.tensor([[14.0, 22.0]] * 4))  # 4 * (3.5, 5.5)
    torch.testing.assert_close(prob.sum(dim=(-2, -1)), torch.ones(1, 4))


def test_soft_argmax_is_sub_pixel_between_two_cells():
    logits = torch.full((1, 1, 8, 10), -50.0)
    logits[0, 0, 2, 4] = logits[0, 0, 2, 5] = 50.0
    coords, _ = soft_argmax(logits)
    torch.testing.assert_close(coords[0, 0], torch.tensor([20.0, 10.0]))  # halfway between 18 and 22


def test_gaussian_target_is_normalised_and_centred():
    # Kept 3 sigma (12 px) from the edges: a Gaussian cut off by the border pulls soft-argmax inward.
    corners = torch.tensor([[[37.3, 21.9], [16.0, 16.0], [47.5, 30.0], [20.0, 25.0]]])
    target = gaussian_targets(corners, (12, 16), sigma_cells=1.0)
    torch.testing.assert_close(target.sum(dim=(-2, -1)), torch.ones(1, 4))
    coords, _ = soft_argmax(torch.log(target.clamp_min(1e-30)))
    torch.testing.assert_close(coords, corners, atol=0.05, rtol=0)


def test_model_shapes():
    model = CornerNet(pretrained=False, width=32).eval()
    out = model(torch.zeros(2, 3, 64, 96))
    assert out["coords"].shape == (2, 4, 2)
    assert out["logits"].shape == (2, 4, 16, 24)  # stride 4
    assert out["prob"].shape == (2, 4, 16, 24)


def test_lr_schedule_warms_up_then_decays_to_the_floor():
    f = [lr_factor(s, 10, 100, 0.01) for s in range(100)]
    assert f[0] == pytest.approx(0.1) and f[9] == pytest.approx(1.0)
    assert all(a >= b for a, b in zip(f[10:], f[11:], strict=False))
    assert lr_factor(100, 10, 100, 0.01) == pytest.approx(0.01)


def test_metrics_are_in_full_resolution_pixels():
    pred = np.zeros((2, 4, 2))
    truth = np.zeros((2, 4, 2))
    truth[0, 0] = [3.0, 4.0]  # 5 px in the half-size image = 10 px at full resolution
    errors = corner_errors(pred, truth, scale=0.5)
    assert errors[0, 0] == pytest.approx(10.0) and errors.sum() == pytest.approx(10.0)
    s = summarize(errors)
    assert s["n_corners"] == 8 and s["median_px"] == 0.0 and s["pck@2px"] == pytest.approx(7 / 8)


class Squares(torch.utils.data.Dataset):
    """A bright square on black; its corners are the targets."""

    def __init__(self, n=8):
        rng = np.random.default_rng(0)
        self.items = []
        for i in range(n):
            x0, y0 = rng.uniform(8, 24, 2)
            s = rng.uniform(16, 28)
            img = torch.zeros(3, 64, 64)
            img[:, int(y0):int(y0 + s), int(x0):int(x0 + s)] = 2.0
            corners = torch.tensor([[x0, y0 + s], [x0 + s, y0 + s], [x0 + s, y0], [x0, y0]], dtype=torch.float32)
            self.items.append((img, corners, {"condition": "day" if i % 2 else "fog"}))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def test_a_few_steps_reduce_the_loss_and_evaluate_reports_by_condition():
    torch.manual_seed(0)
    model = CornerNet(pretrained=False, width=32)
    cfg = TrainConfig(lr=3e-3, backbone_lr=3e-3, accum_steps=2, amp=False)
    optimizer = build_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: 1.0)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    loader = DataLoader(Squares(), batch_size=4)
    device = torch.device("cpu")

    first = corner_loss(model.eval()(next(iter(loader))[0]), next(iter(loader))[1])["loss"].item()
    for _ in range(15):
        last = train_one_epoch(model, loader, optimizer, scheduler, scaler, cfg, device)["loss"]
    assert last < 0.7 * first

    result = evaluate(model, loader, device, scale=1.0, amp=False)
    assert set(result) == {"all", "day", "fog"} and result["all"]["n_corners"] == 32
