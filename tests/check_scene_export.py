"""CPU smoke test for the README export, using synthetic model predictions."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pycolmap
import torch
from PIL import Image

from demo_colmap import demo_fn, parse_args, scene_output_dir


def check_export(root, check_training=False):
    scene = root / "dataset" / "room"
    images = scene / "images"
    images.mkdir(parents=True)
    names = ["01.png", "02.png", "03.png"]
    for name in names:
        Image.new("RGB", (64, 48)).save(images / name)
    # An incomplete reference must not prevent exporting predictions.
    reference = scene / "sparse/0"
    reference.mkdir(parents=True)
    (reference / "points3D.bin").touch()
    output = root / "dataset_vggt_x" / "room"
    assert scene_output_dir("data/set/room/", "_test") == "data/set_test/room"
    args = parse_args([
        "--scene_dir", f"{scene}/", "--model", "vggt", "--shuffle_input",
        "--shared_camera", "--save_camera_depth", "--save_depth",
        "--no_ga_tracks", "--max_points_for_colmap", "64",
    ])
    poses = np.tile(np.eye(4, dtype=np.float32)[:3], (3, 1, 1))
    poses[:, 0, 3] = np.arange(3)
    intrinsics = np.tile(np.float32([[10, 0, 8], [0, 10, 6], [0, 0, 1]]), (3, 1, 1))
    depth = np.linspace(1, 2, 3 * 12 * 16, dtype=np.float32).reshape(3, 12, 16, 1)
    prediction = poses, intrinsics, depth, np.ones(depth.shape[:3], dtype=np.float32)
    with (
        patch.object(torch.cuda, "is_available", return_value=False),
        patch.object(torch.cuda, "get_device_capability", return_value=(8, 0)),
        patch.object(torch.cuda, "reset_peak_memory_stats"),
        patch("demo_colmap.run_VGGT", return_value=prediction),
        patch("demo_colmap.opt_utils.extract_matches", return_value=None),
    ):
        demo_fn(args)

    rec = pycolmap.Reconstruction(str(output / "sparse/0"))
    assert [rec.images[i].name for i in sorted(rec.reg_image_ids())] == names
    assert len(rec.cameras) == 3 and len(rec.points3D) == 64
    assert all(c.model == pycolmap.CameraModelId.PINHOLE for c in rec.cameras.values())
    assert (output / "sparse/points.ply").is_file()
    assert not (output / "eval_results.txt").exists()
    for name in names:
        assert (output / "images" / name).samefile(images / name)
        with np.load(output / "camera_depths" / f"{name}.npz") as archive:
            assert archive["confidence"].shape == archive["depth"].shape == (12, 16)
            assert archive["depth"].min() > 0
        inverse = np.load(output / "estimated_depths" / f"{name}.npy")
        assert inverse.min() == 0 and inverse.max() == 1
        assert np.load(output / "estimated_confs" / f"{name}.npy").shape == (12, 16)

    if check_training:
        from gs_train import DepthDataset, SceneParser, prepare_scene

        data = root / "run/data/room"
        prepare_scene(output, data, factor=2)
        parser = SceneParser(data, factor=2, normalize=False, test_every=8)
        train = DepthDataset(parser, depth_dir=output / "camera_depths", load_depths=True,
                             depth_mode="sampled-high-uniform", depth_quantile=0.5)
        assert list(train.indices) == [1, 2]
        assert train[0]["image"].shape == (24, 32, 3)
        assert train[0]["depths"].numel() > 0


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--training", action="store_true")
    with TemporaryDirectory() as tmp:
        check_export(Path(tmp), cli.parse_args().training)
