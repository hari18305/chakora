from pathlib import Path

import pytest

from chakora.config import load_runway

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "runway_votv.yaml"


def test_loads_votv():
    rw = load_runway(CONFIG)
    assert rw.airport == "VOTV"
    assert [e.ident for e in rw.ends] == ["14", "32"]
    assert rw.landing_end.ident == "14"
    assert rw.far_end.ident == "32"


def test_unit_conversions():
    rw = load_runway(CONFIG)
    assert rw.length_m == pytest.approx(3399.25, abs=0.1)
    assert rw.width_m == pytest.approx(45.72, abs=0.01)
    assert rw.label_width_m == pytest.approx(47.80, abs=0.01)
    assert rw.landing_end.displaced_threshold_m == pytest.approx(406.0, abs=0.1)


def test_reciprocal_headings():
    rw = load_runway(CONFIG)
    diff = (rw.far_end.heading_deg_true - rw.landing_end.heading_deg_true) % 360
    assert diff == pytest.approx(180)


def test_bad_approach_end(tmp_path):
    text = CONFIG.read_text(encoding="utf-8").replace('approach_end: "14"', 'approach_end: "99"')
    bad = tmp_path / "bad.yaml"
    bad.write_text(text, encoding="utf-8")
    with pytest.raises(KeyError):
        load_runway(bad)


CAMERA = Path(__file__).resolve().parents[1] / "configs" / "camera.yaml"


def test_loads_camera():
    from chakora.config import load_camera

    cam = load_camera(CAMERA)
    assert (cam.width_px, cam.height_px) == (1920, 1080)
    assert cam.hfov_deg == pytest.approx(50.0)
    assert cam.offset_body.shape == (3,)


@pytest.mark.parametrize("bad_line", ["hfov_deg: 0", "hfov_deg: 180", "width_px: 0"])
def test_camera_rejects_bad_values(tmp_path, bad_line):
    from chakora.config import load_camera

    key = bad_line.split(":")[0]
    lines = [bad_line if ln.startswith(key + ":") else ln
             for ln in CAMERA.read_text(encoding="utf-8").splitlines()]
    bad = tmp_path / "bad.yaml"
    bad.write_text("\n".join(lines), encoding="utf-8")
    with pytest.raises(ValueError):
        load_camera(bad)
