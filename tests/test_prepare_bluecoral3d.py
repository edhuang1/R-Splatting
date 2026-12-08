"""Unit tests for BlueCoral3D preprocessing math, undistortion, and split invariants."""

from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

import read_write_model as rw
from data_utils.prepare_bluecoral3d import (
    distort_normalized_opencv,
    find_valid_pinhole_camera,
    select_sharp_frames,
    undistort_image_bicubic,
    undistort_points_opencv,
    write_tsv_split,
)


def test_opencv_point_undistort_roundtrip():
    cam = rw.Camera(
        id=1,
        model="OPENCV",
        width=1920,
        height=1080,
        params=np.array([1430.0, 1420.0, 960.0, 540.0, -0.10, 0.12, -0.008, 0.009]),
    )
    rng = np.random.default_rng(0)
    xn = rng.uniform(-0.55, 0.55, size=200)
    yn = rng.uniform(-0.35, 0.35, size=200)
    fx, fy, cx, cy, k1, k2, p1, p2 = cam.params
    xd, yd = distort_normalized_opencv(xn, yn, k1, k2, p1, p2)
    xys = np.column_stack([fx * xd + cx, fy * yd + cy])
    recovered = undistort_points_opencv(xys, cam)
    max_err = float(np.max(np.abs(recovered - np.column_stack([xn, yn]))))
    assert max_err < 1e-6, f"OpenCV undistort roundtrip error too high: {max_err}"


def test_valid_pinhole_zero_black_borders_and_bicubic_alignment():
    dist_cam = rw.Camera(
        id=1,
        model="OPENCV",
        width=1920,
        height=1080,
        params=np.array([1430.0, 1420.0, 960.0, 540.0, -0.14, 0.08, 0.005, -0.006]),
    )
    pin_cam = find_valid_pinhole_camera(dist_cam, out_w=1888, out_h=1056)
    assert pin_cam.model == "PINHOLE"
    assert pin_cam.width == 1888 and pin_cam.height == 1056
    assert pin_cam.params[2] == 944.0 and pin_cam.params[3] == 528.0

    # Verify all 4 corners map strictly inside source bounds
    fx_d, fy_d, cx_d, cy_d, k1, k2, p1, p2 = dist_cam.params
    fx_u, fy_u, cx_u, cy_u = pin_cam.params
    corners = np.array([[0.5, 0.5], [1887.5, 0.5], [0.5, 1055.5], [1887.5, 1055.5]])
    xn = (corners[:, 0] - cx_u) / fx_u
    yn = (corners[:, 1] - cy_u) / fy_u
    xd, yd = distort_normalized_opencv(xn, yn, k1, k2, p1, p2)
    ux = fx_d * xd + cx_d
    uy = fy_d * yd + cy_d
    assert (ux >= 0.5).all() and (ux <= 1919.5).all()
    assert (uy >= 0.5).all() and (uy <= 1079.5).all()

    # Identity distortion should reproduce constant ramp cleanly via bicubic warp
    id_dist = rw.Camera(1, "OPENCV", 128, 96, np.array([100.0, 100.0, 64.0, 48.0, 0.0, 0.0, 0.0, 0.0]))
    id_pin = rw.Camera(1, "PINHOLE", 128, 96, np.array([100.0, 100.0, 64.0, 48.0]))
    ramp_x = np.linspace(0, 255, 128, dtype=np.float32)
    ramp_y = np.linspace(0, 255, 96, dtype=np.float32)
    gx, gy = np.meshgrid(ramp_x, ramp_y)
    synth = np.stack([gx, gy, 0.5 * (gx + gy)], axis=-1).round().astype(np.uint8)
    out = undistort_image_bicubic(synth, id_dist, id_pin)
    interior_err = np.abs(out[4:-4, 4:-4].astype(np.float32) - synth[4:-4, 4:-4].astype(np.float32)).max()
    assert interior_err <= 1.0, f"Identity bicubic warp error: {interior_err}"


def test_sharp_selection_and_tsv_split():
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        paths = []
        rng = np.random.default_rng(42)
        for i in range(6):
            p = td_path / f"{i+1:04d}.jpg"
            # Even frames: blurry/smooth; odd frames: high-frequency crisp texture
            if i % 2 == 0:
                arr = np.full((64, 64, 3), 128, dtype=np.uint8)
            else:
                arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
            Image.fromarray(arr).save(p, "JPEG", quality=95)
            paths.append(p)
        picked = select_sharp_frames(paths, target_frames=3, min_rel_sharpness=0.1)
        picked_names = [p.name for p, _ in picked]
        assert picked_names == ["0002.jpg", "0004.jpg", "0006.jpg"], f"Unexpected picks: {picked_names}"

        tsv = td_path / "train_test_split.tsv"
        names = [f"{i:04d}.jpg" for i in range(1, 101)]
        n_tr, n_te = write_tsv_split(names, tsv, test_interval=25)
        assert n_tr + n_te == 100 and n_te == 4
        lines = tsv.read_text(encoding="utf-8").splitlines()[1:]
        assert lines[0].split("\t")[2] == "train"  # endpoint 0001.jpg stays in train
        assert lines[-1].split("\t")[2] == "train"  # endpoint 0100.jpg stays in train


if __name__ == "__main__":
    test_opencv_point_undistort_roundtrip()
    test_valid_pinhole_zero_black_borders_and_bicubic_alignment()
    test_sharp_selection_and_tsv_split()
    print("All prepare_bluecoral3d unit tests PASSED.")
