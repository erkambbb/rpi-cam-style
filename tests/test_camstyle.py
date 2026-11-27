import os
import sys
import tempfile

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from camstyle import CamStyle, CamStyleParams, load_reference  # noqa: E402


def _frame(h=720, w=1280, seed=1):
    rng = np.random.default_rng(seed)
    base = np.linspace(40, 200, h, dtype=np.float32)[:, None, None] * np.ones((1, w, 3), np.float32)
    base += rng.normal(0, 8, (h, w, 3))
    return np.clip(base, 0, 255).astype(np.uint8)


def test_camera_fov_12mm_imx477():
    p = CamStyleParams(focal_mm=12.0)
    assert abs(p.camera_hfov_deg - 29.36) < 0.05
    assert 15.5 < p.camera_vfov_deg < 17.5  # 16:9 output


def test_output_shape_and_dtype():
    p = CamStyleParams(source_hfov_deg=60, out_width=640, out_height=360, seed=0)
    out = CamStyle(p).stylize(_frame(720, 1280))
    assert out.shape == (360, 640, 3) and out.dtype == np.uint8


def test_narrow_source_fov_is_rejected():
    p = CamStyleParams(source_hfov_deg=20.0)
    with pytest.raises(ValueError):
        CamStyle(p).stylize(_frame())


def test_deterministic_with_seed():
    p = CamStyleParams(source_hfov_deg=60, seed=7)
    a = CamStyle(p).stylize(_frame())
    b = CamStyle(CamStyleParams(source_hfov_deg=60, seed=7)).stylize(_frame())
    assert np.array_equal(a, b)


def test_matched_fov_is_identity_geometry_without_distortion():
    p = CamStyleParams(source_hfov_deg=29.36, k1=0.0, out_width=1280, out_height=720)
    p.source_hfov_deg = p.camera_hfov_deg
    from camstyle.core import Geometry
    g = Geometry(720, 1280, p)
    xs, ys = np.array([100.0, 640.0, 1200.0]), np.array([50.0, 360.0, 700.0])
    ox, oy = g.src_to_out(xs, ys)
    assert np.allclose(ox, xs, atol=1e-3) and np.allclose(oy, ys, atol=1e-3)


def test_inverse_mapping_matches_forward_maps():
    from camstyle.core import Geometry
    p = CamStyleParams(source_hfov_deg=60, k1=-0.08, out_width=640, out_height=360)
    g = Geometry(720, 1280, p)
    mx, my = g.maps()
    # pick output pixels, take their source positions, invert back
    u = np.array([10.0, 320.0, 600.0, 200.0])
    v = np.array([5.0, 180.0, 350.0, 300.0])
    sx = mx[v.astype(int), u.astype(int)].astype(float)
    sy = my[v.astype(int), u.astype(int)].astype(float)
    ox, oy = g.src_to_out(sx, sy)
    assert np.allclose(ox, u, atol=0.05) and np.allclose(oy, v, atol=0.05)


def test_boxes_follow_geometry_and_scale_up():
    # source 60 deg, camera 28.6 deg -> center crop zooms in by ~2x horizontally
    p = CamStyleParams(source_hfov_deg=60, k1=0.0, out_width=1280, out_height=720)
    cs = CamStyle(p)
    box = (0, 0.5, 0.5, 0.02, 0.02)  # tiny box at the center
    out = cs.transform_yolo_boxes([box], 720, 1280)
    assert len(out) == 1
    _, cx, cy, w, h = out[0]
    assert abs(cx - 0.5) < 0.01 and abs(cy - 0.5) < 0.01
    assert w > 0.02 * 1.5  # zoomed in


def test_box_outside_crop_is_dropped():
    p = CamStyleParams(source_hfov_deg=60, k1=0.0, out_width=1280, out_height=720)
    cs = CamStyle(p)
    out = cs.transform_yolo_boxes([(0, 0.02, 0.5, 0.02, 0.02)], 720, 1280)
    assert out == []


def test_reference_histogram_match_pulls_colors(tmp_path):
    # reference frames that are much darker and bluer than the source
    for i in range(3):
        ref = np.zeros((200, 300, 3), np.uint8)
        ref[..., 0] = 90 + i   # B
        ref[..., 1] = 70       # G
        ref[..., 2] = 60       # R
        cv2.imwrite(str(tmp_path / f"r{i}.png"), ref)
    import glob
    ref = load_reference(sorted(glob.glob(str(tmp_path / "*.png"))), ignore_top_px=0)
    src = _frame()
    base = CamStyle(CamStyleParams(source_hfov_deg=60, seed=0, match_strength=0.0)).stylize(src)
    matched = CamStyle(CamStyleParams(source_hfov_deg=60, seed=0, match_strength=1.0), ref).stylize(src)
    assert matched.mean() < base.mean()


def test_encode_jpeg(tmp_path):
    cs = CamStyle(CamStyleParams(source_hfov_deg=60))
    out = cs.stylize(_frame())
    path = str(tmp_path / "x.jpg")
    cs.encode(out, path)
    assert os.path.getsize(path) > 0


def test_tone_match_does_not_create_bands():
    # narrow sky-like gradient must not be stretched into steps
    from camstyle.core import _histogram_match
    h, w = 200, 300
    img = np.linspace(0.55, 0.62, h, dtype=np.float32)[:, None, None] * np.ones((1, w, 3), np.float32)
    ref = np.tile(np.linspace(0.1, 0.9, 256, dtype=np.float32), (3, 1))
    out = _histogram_match(img, ref, 1.0)
    step = np.abs(np.diff(out[:, 0, 1]))
    assert step.max() < 0.01          # smooth, no jumps
    assert np.all(np.diff(out[:, 0, 1]) >= -1e-6)  # monotone


def test_jitter_varies_frames_but_is_reproducible():
    f = _frame(720, 1280)
    mk = lambda: CamStyle(CamStyleParams(source_hfov_deg=60, out_width=640, out_height=360, jitter=1.0, seed=5))
    a, b = mk(), mk()
    a1, a2 = a.stylize(f), a.stylize(f)
    b1 = b.stylize(f)
    assert not np.array_equal(a1, a2)      # frames differ
    assert np.array_equal(a1, b1)          # same seed, same sequence


def test_uniform_haze_lowers_contrast():
    f = _frame(720, 1280)
    base = CamStyle(CamStyleParams(source_hfov_deg=60, photon_scale=0, read_noise=0, haze=0)).stylize(f)
    hazy = CamStyle(CamStyleParams(source_hfov_deg=60, photon_scale=0, read_noise=0, haze=0, haze_uniform=0.2)).stylize(f)
    assert hazy.std() < base.std()


def test_motion_kernel_is_a_normalized_streak():
    from camstyle.core import motion_kernel
    assert motion_kernel(0.5, 30) is None
    k = motion_kernel(7.0, 0.0)
    assert abs(k.sum() - 1) < 1e-5
    rows = np.nonzero(k.sum(axis=1) > 1e-6)[0]
    cols = np.nonzero(k.sum(axis=0) > 1e-6)[0]
    assert len(rows) == 1 and 7 <= len(cols) <= 9          # horizontal streak, 7 px long
    kv = motion_kernel(5.0, 90.0)
    assert len(np.nonzero(kv.sum(axis=0) > 1e-6)[0]) == 1  # vertical streak


def _sharp(h=360, w=640):
    img = np.full((h, w, 3), 128, np.uint8)
    img[:, ::8] = 255                                       # vertical lines: horizontal blur smears them
    return img


def test_defaults_have_no_motion_blur():
    p = lambda: CamStyleParams(source_hfov_deg=60, out_width=640, out_height=360, seed=3)
    a = CamStyle(p()).stylize(_frame(720, 1280))
    b, boxes = CamStyle(p()).stylize_with_boxes(_frame(720, 1280), [(10, 10, 20, 20)])
    assert np.array_equal(a, b) and boxes == [(10.0, 10.0, 20.0, 20.0)]


def test_camera_motion_blur_smears_frame_and_grows_boxes():
    f = cv2.resize(_sharp(), (1280, 720), interpolation=cv2.INTER_NEAREST)
    kw = dict(source_hfov_deg=60, out_width=640, out_height=360, photon_scale=0, read_noise=0,
              blur_sigma=0, chroma_aberration=0, vignette=0, haze=0, k1=0, seed=1)
    sharp = CamStyle(CamStyleParams(**kw)).stylize(f)
    out, boxes = CamStyle(CamStyleParams(motion_blur=6.0, motion_prob=1.0, **kw)).stylize_with_boxes(
        f, [(100, 100, 110, 110)])
    assert out.std() < sharp.std()
    x1, y1, x2, y2 = boxes[0]
    assert (x2 - x1) + (y2 - y1) > 20.0 + 0.4               # streak of >= 1 px adds to the box
    assert x1 <= 100 and y1 <= 100 and x2 >= 110 and y2 >= 110


def test_target_blur_only_near_the_box():
    f = cv2.resize(_sharp(), (1280, 720), interpolation=cv2.INTER_NEAREST)
    kw = dict(source_hfov_deg=60, out_width=640, out_height=360, photon_scale=0, read_noise=0,
              blur_sigma=0, chroma_aberration=0, vignette=0, haze=0, k1=0, seed=2)
    sharp = CamStyle(CamStyleParams(**kw)).stylize(f)
    out, boxes = CamStyle(CamStyleParams(target_blur=8.0, target_prob=1.0, **kw)).stylize_with_boxes(
        f, [(300, 150, 340, 190)])
    diff = np.abs(out.astype(int) - sharp.astype(int)).sum(axis=2)
    assert diff[150:190, 300:340].mean() > 5                 # the object is smeared
    assert diff[:100].max() == 0 and diff[:, :250].max() == 0  # far from it nothing changes
    assert boxes[0][2] - boxes[0][0] >= 40 and boxes[0][3] - boxes[0][1] >= 40


def test_cli_dataset_with_motion_blur_keeps_boxes_valid(tmp_path):
    from camstyle.cli import run
    src = tmp_path / "ds"
    (src / "images" / "train").mkdir(parents=True)
    (src / "labels" / "train").mkdir(parents=True)
    cv2.imwrite(str(src / "images" / "train" / "a.png"), _frame(720, 1280))
    (src / "labels" / "train" / "a.txt").write_text("0 0.5 0.5 0.02 0.02\n")
    out = tmp_path / "out"
    assert run([str(src), str(out), "--source-hfov", "60", "--out-size", "640x360", "--motion-blur", "5",
                "--motion-prob", "1", "--target-blur", "5", "--target-prob", "1"]) == 0
    cls, cx, cy, w, h = map(float, (out / "labels" / "train" / "a.txt").read_text().split())
    assert cls == 0 and 0 < cx < 1 and 0 < cy < 1 and 0 < w < 0.2 and 0 < h < 0.2
