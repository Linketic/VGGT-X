"""Train and evaluate 3D Gaussian splats on a VGGT-X reconstruction."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import lru_cache, partial
import json
import math
from pathlib import Path
import runpy
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pycolmap
from PIL import Image
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "third_party" / "gsplat"
if not (UPSTREAM / "examples" / "simple_trainer.py").is_file():
    raise SystemExit("Run git submodule update --init --recursive third_party/gsplat")
sys.path.insert(0, str(UPSTREAM))


def load_trainer():
    # Keep the real module names importable by spawned data workers. Only the
    # upstream trainer needs these short aliases, which conflict with other packages.
    from third_party.gsplat.examples import gsplat_viewer, utils
    from third_party.gsplat.examples.datasets import traj
    # SceneParser replaces the legacy COLMAP reader used by gsplat 1.5.3.
    with patch.object(pycolmap, "SceneManager", create=True, new=None):
        from third_party.gsplat.examples.datasets import colmap

    aliases = {"datasets.colmap": colmap, "datasets.traj": traj,
               "gsplat_viewer": gsplat_viewer, "utils": utils}
    previous = {key: sys.modules[key] for key in aliases if key in sys.modules}
    sys.modules.update(aliases)
    try:
        from third_party.gsplat.examples import simple_trainer
        return simple_trainer
    finally:
        for key in aliases:
            sys.modules.pop(key, None)
        sys.modules.update(previous)


trainer = load_trainer()
from gsplat import export_splats
from gsplat.distributed import cli
from gsplat.strategy import DefaultStrategy, MCMCStrategy


CAPS = {
    "Barn": 882_712,
    "Caterpillar": 1_267_267,
    "Courthouse": 551_910,
    "Ignatius": 3_404_402,
    "Meetingroom": 1_161_601,
    "Truck": 3_019_416,
}

# Scene caps and downsampling from CityGaussian's VGGT-X MipNeRF360 script.
MIPNERF360 = {
    "bicycle": (6_543_652, 4),
    "bonsai": (1_251_501, 2),
    "counter": (1_185_185, 2),
    "flowers": (3_854_928, 4),
    "garden": (5_838_855, 4),
    "kitchen": (1_796_567, 2),
    "room": (1_566_821, 2),
    "stump": (5_527_031, 4),
    "treehill": (3_897_537, 4),
}

# Scene caps from CityGaussian's VGGT-X CO3Dv2 script.
CO3DV2 = {
    "apple": 319_666,
    "bench": 1_082_101,
    "hydrant": 2_339_815,
    "skateboard": 304_921,
    "teddybear": 326_713,
}

class CappedDefaultStrategy(DefaultStrategy):
    """Use standard gradient densification under the benchmark's Gaussian cap."""

    @torch.no_grad()
    def _grow_gs(self, params, optimizers, state, step):
        remaining = self.cap_max - len(params["means"])
        if remaining <= 0:
            return 0, 0
        # The default 2D-radius split override is off. Each split or duplicate
        # adds one net Gaussian, so limiting gradient candidates enforces the cap.
        assert self.refine_scale2d_stop_iter == 0
        gradients = state["grad2d"]
        scores = gradients / state["count"].clamp_min(1)
        if remaining < len(scores):
            keep = scores.topk(remaining, sorted=False).indices
            state["grad2d"] = torch.zeros_like(gradients)
            state["grad2d"][keep] = gradients[keep]
        return super()._grow_gs(params, optimizers, state, step)


def resize_dimension(dimension, factor, mipnerf360):
    if mipnerf360:
        return (2 * dimension + factor) // (2 * factor)
    return round(dimension / factor)


class SceneParser:
    """Use the CityGaussian split order and per-axis intrinsic scaling."""

    def __init__(self, data_dir, factor, normalize, test_every):
        scene = Path(data_dir)
        assert factor in (1, 2, 4) and not normalize
        mipnerf360 = scene.name in MIPNERF360
        rec = pycolmap.Reconstruction(str(scene / "sparse/0"))
        self.test_every = test_every
        self.image_names = []
        self.image_paths = []
        self.camera_ids = []
        self.Ks_dict = {}
        poses = []
        shared_params = np.mean(
            [rec.cameras[rec.images[i].camera_id].params for i in rec.reg_image_ids()],
            axis=0,
        )
        for image_id in sorted(rec.reg_image_ids()):
            image = rec.images[image_id]
            camera = rec.cameras[image.camera_id]
            if camera.model != pycolmap.CameraModelId.PINHOLE:
                raise ValueError(f"Expected PINHOLE for {image.name}")
            cam_to_world = np.eye(4)
            cam_to_world[:3] = image.cam_from_world.inverse().matrix()
            poses.append(cam_to_world)
            self.image_names.append(image.name)
            self.image_paths.append(scene / "images" / image.name)
            self.camera_ids.append(image.camera_id)
            width, height = camera.width, camera.height
            sx = resize_dimension(width, factor, mipnerf360) / width
            sy = resize_dimension(height, factor, mipnerf360) / height
            fx, fy, cx, cy = shared_params
            self.Ks_dict[image.camera_id] = np.array(
                [[sx * fx, 0, sx * cx], [0, sy * fy, sy * cy], [0, 0, 1]],
            )

        self.camtoworlds = np.stack(poses)
        self.params_dict = dict.fromkeys(self.camera_ids, ())
        self.mask_dict = dict.fromkeys(self.camera_ids)
        self.points = np.array([point.xyz for point in rec.points3D.values()], dtype=np.float32)
        self.points_rgb = np.array([point.color for point in rec.points3D.values()], dtype=np.uint8)
        centers = self.camtoworlds[:, :3, 3]
        self.scene_scale = np.linalg.norm(centers - centers.mean(axis=0), axis=1).max()


class DepthDataset(trainer.Dataset):
    """Sample confident camera-space depths for gsplat's native disparity loss."""

    def __init__(self, parser, *, depth_dir, depth_mode, depth_quantile,
                 split="train", patch_size=None, load_depths=False):
        super().__init__(parser, split=split, patch_size=patch_size)
        self.depth_mode = depth_mode
        self.depth_quantile = depth_quantile
        self.depth_paths = None
        if load_depths:
            if patch_size is not None:
                raise ValueError("Depth supervision requires full-image training")
            self.depth_paths = [depth_dir / f"{parser.image_names[i]}.npz" for i in self.indices]
            missing = next((path for path in self.depth_paths if not path.is_file()), None)
            if missing is not None:
                raise FileNotFoundError(f"Missing camera depth: {missing}")

    def __getitem__(self, item):
        data = super().__getitem__(item)
        if self.depth_paths is None:
            return data

        height, width = data["image"].shape[:2]
        y, x, valid, depth, _ = self.depth_grid(item, height, width)
        rows, cols = np.nonzero(valid)
        data["points"] = torch.from_numpy(np.column_stack((x[cols], y[rows]))).float()
        data["depths"] = torch.from_numpy(depth[valid]).float()
        return data

    def depth_grid(self, item, height, width):
        path = self.depth_paths[item]
        with np.load(path, allow_pickle=False) as prediction:
            depth = prediction["depth"]
            confidence = prediction["confidence"]
        if depth.ndim != 2 or depth.shape != confidence.shape:
            raise ValueError(f"Expected matching H×W camera depth and confidence: {path}")

        source_h, source_w = depth.shape
        stride = 4 if self.depth_mode == "sampled-high-uniform" else 1
        depth, confidence = depth[::stride, ::stride], confidence[::stride, ::stride]
        y = (np.arange(0, source_h, stride) + 0.5) * height / source_h - 0.5
        x = (np.arange(0, source_w, stride) + 0.5) * width / source_w - 0.5
        valid = np.isfinite(depth) & (depth > 1e-6) & np.isfinite(confidence) & (confidence > 0)
        valid &= (y[:, None] >= 0) & (y[:, None] <= height - 1)
        valid &= (x[None, :] >= 0) & (x[None, :] <= width - 1)
        if not valid.any():
            raise ValueError(f"No valid camera depths: {path}")
        if self.depth_mode != "all-weighted":
            valid &= confidence >= np.quantile(confidence[valid], self.depth_quantile)
        return y, x, valid, depth, confidence


class DepthRunner(trainer.Runner):
    def rasterize_splats(self, *args, **kwargs):
        renders, alphas, info = super().rasterize_splats(*args, **kwargs)
        if kwargs.get("render_mode") == "RGB+ED":
            rgb, depth = renders.split((3, 1), dim=-1)
            # An uncovered ray has Z=0. Use far depth before taking its inverse.
            depth = torch.where(depth > 0, depth.clamp_min(self.cfg.near_plane), self.cfg.far_plane)
            renders = torch.cat((rgb, depth), dim=-1)
        return renders, alphas, info


class WeightedDepthRunner(DepthRunner):
    @lru_cache(maxsize=384)
    def confidence_weights(self, item, height, width):
        _, _, valid, _, confidence = self.trainset.depth_grid(item, height, width)
        weights = torch.from_numpy(confidence[valid]).float()
        return weights / weights.sum()

    def rasterize_splats(self, *args, **kwargs):
        if kwargs.get("render_mode") == "RGB+ED":
            image_id = kwargs["image_ids"].item()
            self.depth_weights = self.confidence_weights(image_id, kwargs["height"], kwargs["width"])
        return super().rasterize_splats(*args, **kwargs)

    def l1_loss(self, pred, target):
        # The pinned trainer supplies [B,H,W,3] RGB and [B,M] sampled disparity.
        if pred.ndim == 2:
            assert pred.shape == target.shape == (1, self.depth_weights.numel())
            return ((pred - target).abs() * self.depth_weights.to(pred)).sum()
        return F.l1_loss(pred, target)


def prepare_scene(scene, output, factor, pre_resized_images=None):
    output.mkdir(parents=True)
    mipnerf360 = scene.name in MIPNERF360
    (output / "sparse").symlink_to(scene / "sparse", target_is_directory=True)
    if factor == 1:
        (output / "images").symlink_to(scene / "images", target_is_directory=True)
        return
    rec = pycolmap.Reconstruction(str(scene / "sparse/0"))

    def resize(image_id):
        image = rec.images[image_id]
        camera = rec.cameras[image.camera_id]
        size = tuple(resize_dimension(dimension, factor, mipnerf360) for dimension in (camera.width, camera.height))
        if pre_resized_images is not None:
            with Image.open(pre_resized_images / image.name) as rgb:
                if rgb.size != size:
                    raise ValueError(f"Expected pre-resized dimensions {size} for {image.name}")
            return
        with Image.open(scene / "images" / image.name) as rgb:
            if rgb.size != (camera.width, camera.height):
                raise ValueError(f"Image and COLMAP dimensions differ for {image.name}")
            target = output / "images" / image.name
            target.parent.mkdir(exist_ok=True, parents=True)
            rgb.convert("RGB").resize(size, Image.Resampling.LANCZOS).save(
                target, subsampling=0, quality=100,
            )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(resize, rec.reg_image_ids()))
    if pre_resized_images is not None:
        (output / "images").symlink_to(pre_resized_images, target_is_directory=True)


def training_worker(local_rank, rank, world_size, args):
    cfg, cap, depth_dir, depth_mode, depth_quantile = args
    cfg.strategy.cap_max = cap // world_size + int(rank < cap % world_size)
    cfg.adjust_steps(1 / world_size)
    if min(cfg.max_steps, cfg.sh_degree_interval, cfg.strategy.refine_every) < 1:
        raise ValueError("Training schedule is too short for the GPU count")
    trainer.Parser = SceneParser
    if depth_dir is None:
        runner = trainer.Runner(local_rank, rank, world_size, cfg)
    else:
        dataset = partial(DepthDataset, depth_dir=depth_dir, depth_mode=depth_mode, depth_quantile=depth_quantile)
        with patch.object(trainer, "Dataset", dataset):
            runner_class = WeightedDepthRunner if depth_mode == "all-weighted" else DepthRunner
            runner = runner_class(local_rank, rank, world_size, cfg)
    if len(runner.splats["means"]) > cfg.strategy.cap_max:
        raise ValueError("Initialization already exceeds the Gaussian cap")
    if rank == 0:
        print(f"Train images: {len(runner.trainset)}, test images: {len(runner.valset)}", flush=True)
    exponential_lr = torch.optim.lr_scheduler.ExponentialLR

    def schedule(optimizer, gamma):
        if runner.pose_optimizers and optimizer is runner.pose_optimizers[0]:
            gamma = 0.1 ** (1 / cfg.max_steps)
        return exponential_lr(optimizer, gamma=gamma)

    initial_depth_weight = cfg.depth_lambda
    pre_backward = cfg.strategy.step_pre_backward

    def depth_step(strategy, *, step, **kwargs):
        progress = step / max(cfg.max_steps - 1, 1)
        cfg.depth_lambda = initial_depth_weight * (1 + math.cos(math.pi * progress)) / 2
        if rank == 0 and step in {0, cfg.max_steps // 2, cfg.max_steps - 1}:
            print(f"Depth weight at step {step}: {cfg.depth_lambda:.6g}", flush=True)
        return pre_backward(step=step, **kwargs)

    with patch.object(torch.optim.lr_scheduler, "ExponentialLR", side_effect=schedule):
        if depth_dir is None:
            runner.train()
            return
        with (
            patch.object(cfg, "depth_lambda", initial_depth_weight),
            patch.object(type(cfg.strategy), "step_pre_backward", depth_step),
        ):
            if isinstance(runner, WeightedDepthRunner):
                # Scope the loss adapter to the example trainer, leaving torch.nn.functional intact.
                functions = SimpleNamespace(**vars(F))
                functions.l1_loss = runner.l1_loss
                try:
                    with patch.object(trainer, "F", functions):
                        runner.train()
                finally:
                    runner.confidence_weights.cache_clear()
            else:
                runner.train()


def write_poses(path, dataset):
    parser = dataset.parser
    poses = {
        parser.image_names[index]: parser.camtoworlds[index].tolist()
        for index in dataset.indices
    }
    path.write_text(json.dumps(poses))


def pose_metrics(reference, parser, device):
    evaluate_auc = runpy.run_path(str(ROOT / "utils" / "metric_torch.py"))["evaluate_auc"]

    rec = pycolmap.Reconstruction(str(reference / "sparse/0"))
    gt = {rec.images[i].name: rec.images[i].cam_from_world.matrix() for i in rec.reg_image_ids()}

    def as_se3(w2c):
        matrix = torch.eye(4, device=device).repeat(len(w2c), 1, 1)
        w2c = torch.as_tensor(w2c, dtype=matrix.dtype, device=device)
        matrix[:, :3, :3] = w2c[:, :3, :3]
        matrix[:, 3, :3] = w2c[:, :3, 3]
        return matrix

    pred = as_se3(np.linalg.inv(parser.camtoworlds))
    ref = as_se3(np.stack([gt[name] for name in parser.image_names]))
    return {key: float(value) for key, value in evaluate_auc(pred, ref, device).items()}


def load_final_splats(runner, out, step, ranks):
    shards = [
        torch.load(out / "ckpts" / f"ckpt_{step}_rank{rank}.pt", weights_only=True, map_location="cpu")
        for rank in range(ranks)
    ]
    if any(shard["step"] != step for shard in shards):
        raise ValueError("Checkpoint shards must come from the same final training step")
    splats = {key: torch.cat([shard["splats"][key] for shard in shards]) for key in runner.splats}
    for name, value in splats.items():
        if not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite learned Gaussian parameter {name}")
        runner.splats[name] = torch.nn.Parameter(value.to(runner.device), requires_grad=False)
    del runner.optimizers
    return splats, shards[0].get("pose_adjust")


def evaluate_test_views(runner, step):
    runner.ssim = trainer.fused_ssim
    write_image = trainer.imageio.imwrite
    with patch.object(trainer.imageio, "imwrite", side_effect=lambda path, image: write_image(
        path, image, compress_level=1,
    )):
        runner.eval(step, stage="test")


def finish(cfg, ranks, alignment_steps, training_seconds, reference, depth_mode, depth_quantile, vanilla_3dgs):
    trainer.Parser = SceneParser
    runner = trainer.Runner(0, 0, 1, replace(cfg, depth_loss=False))
    out = Path(cfg.result_dir)
    step = cfg.max_steps // ranks - 1
    splats, train_pose_state = load_final_splats(runner, out, step, ranks)
    ply = out / "gaussians.ply"
    export_splats(**splats, save_to=str(ply))
    with ply.open("rb") as stream:
        header = [stream.readline() for _ in range(3)]
    if header[2].strip() != f"element vertex {len(splats['means'])}".encode():
        raise ValueError("PLY vertex count differs from the merged checkpoints")

    # Align held-out cameras against frozen Gaussians before scoring their renders.
    device = runner.device
    pose = trainer.CameraOptModule(len(runner.valset)).to(device)
    pose.zero_init()
    optimizer = torch.optim.Adam(pose.parameters(), lr=cfg.pose_opt_lr, eps=1e-15)
    schedule = torch.optim.lr_scheduler.ExponentialLR(
        optimizer, gamma=0.1 ** (1 / max(1, alignment_steps)),
    )
    loader = torch.utils.data.DataLoader(
        runner.valset, shuffle=True, num_workers=2, persistent_workers=True,
    )
    alignment_start = perf_counter()
    aligned = 0
    while aligned < alignment_steps:
        for data in loader:
            image = data["image"].to(device) / 255.0
            height, width = image.shape[1:3]
            c2w = pose(data["camtoworld"].to(device), data["image_id"].to(device))
            rgb, _, _ = runner.rasterize_splats(
                c2w, data["K"].to(device), width, height, sh_degree=cfg.sh_degree,
                near_plane=cfg.near_plane, far_plane=cfg.far_plane,
            )
            rgb = rgb.permute(0, 3, 1, 2)
            image = image.permute(0, 3, 1, 2)
            loss = 0.8 * F.l1_loss(rgb, image) + 0.2 * (1 - trainer.fused_ssim(rgb, image))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            aligned += 1
            if aligned % 500 == 0:
                print(f"Test pose alignment {aligned}/{alignment_steps}", flush=True)
            if aligned == alignment_steps:
                break
    torch.cuda.synchronize()
    alignment_seconds = perf_counter() - alignment_start
    with torch.no_grad():
        updates = [(runner.valset, pose)] if alignment_steps else []
        if cfg.pose_opt:
            runner.pose_adjust.load_state_dict(train_pose_state)
            updates.append((runner.trainset, runner.pose_adjust))
        for dataset, module in updates:
            indices = dataset.indices
            old = torch.as_tensor(runner.parser.camtoworlds[indices], dtype=torch.float32, device=device)
            runner.parser.camtoworlds[indices] = module(old, torch.arange(len(indices), device=device)).cpu()
    write_poses(out / "test_poses.json", runner.valset)
    write_poses(out / "train_poses.json", runner.trainset)
    test_images = len(runner.valset)
    evaluate_test_views(runner, step)
    runner.valset = runner.trainset
    with patch.object(trainer.imageio, "imwrite", return_value=None):
        runner.eval(step, stage="train_views")

    stats = {
        split: json.loads((out / "stats" / f"{split}_step{step:04d}.json").read_text())
        for split in ("test", "train_views")
    }
    rank_stats = [
        json.loads((out / "stats" / f"train_step{step:04d}_rank{rank}.json").read_text())
        for rank in range(ranks)
    ]
    stats.update(
        gpus=ranks, train_steps=step + 1, training_views=(step + 1) * ranks,
        train_images=len(runner.trainset), test_images=test_images,
        train_seconds=max(item["ellipse_time"] for item in rank_stats),
        training_wall_seconds=training_seconds, test_alignment_seconds=alignment_seconds,
        test_alignment_steps=alignment_steps, train_peak_gib=[item["mem"] for item in rank_stats],
        downsample_factor=cfg.data_factor,
        antialiased=cfg.antialiased,
        train_pose_opt=cfg.pose_opt,
        densification="classic" if isinstance(cfg.strategy, DefaultStrategy) else "mcmc",
        initial_points=len(runner.parser.points), train_pose_lr_final_factor=0.1,
        gaussians=len(splats["means"]),
    )
    if reference is not None:
        stats["pose"] = pose_metrics(reference, runner.parser, runner.device)
    if vanilla_3dgs:
        stats["gs_recipe"] = "vanilla-3dgs"
    if cfg.depth_loss:
        stats["depth_supervision"] = {
            "initial_weight": cfg.depth_lambda, "schedule": "cosine-to-zero", "mode": depth_mode,
        }
        if depth_mode != "all-weighted" and depth_quantile != 0.5:
            stats["depth_supervision"]["confidence_quantile"] = depth_quantile
    (out / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True, help="VGGT-X COLMAP output for one scene")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Original scene for COLMAP pose evaluation")
    parser.add_argument("--train-views", type=int, default=30_000)
    parser.add_argument("--alignment-steps", type=int)
    parser.add_argument("--test-every", type=int, default=8,
                        help="Hold out every Nth registered image in COLMAP ID order")
    parser.add_argument("--gaussian-cap", type=int,
                        help="Override the dataset Gaussian cap (custom scenes use the gsplat MCMC default)")
    parser.add_argument("--pre-resized-images", type=Path, help="Use pre-resized images for the dataset's downsampling factor")
    parser.add_argument("--antialiased", action=argparse.BooleanOptionalAction,
                        help="Use antialiased rasterization (default: enabled except for --vanilla-3dgs)")
    parser.add_argument("--fixed-train-poses", action="store_true", help="Freeze the training camera poses")
    parser.add_argument("--classic-densification", action="store_true", help="Use capped gradient-based densification")
    parser.add_argument("--vanilla-3dgs", action="store_true",
                        help="Use standard 3DGS initialization and densification with camera poses frozen")
    parser.add_argument("--pose-lr", type=float, default=1e-4,
                        help="Initial learning rate for both training and held-out camera poses")
    parser.add_argument("--depth-weight", type=float,
                        help="Initial camera-depth loss weight, cosine-decayed to zero "
                             "(default: 0.01, or 0 for --vanilla-3dgs). Use 0 to disable.")
    parser.add_argument("--depth-dir", type=Path,
                        help="Directory of per-image camera depth archives (default: SCENE/camera_depths)")
    parser.add_argument("--depth-mode", choices=("sampled-high-uniform", "high-uniform", "all-weighted"),
                        default="sampled-high-uniform", help="Select depth pixels and how to weight them")
    parser.add_argument("--depth-confidence-quantile", type=float, default=0.5,
                        help="Per-image confidence cutoff quantile for uniform depth supervision")
    args = parser.parse_args()
    if args.antialiased is None:
        args.antialiased = not args.vanilla_3dgs
    if args.depth_weight is None:
        args.depth_weight = 0.0 if args.vanilla_3dgs else 0.01
    if not np.isfinite(args.pose_lr) or args.pose_lr <= 0:
        parser.error("--pose-lr must be finite and positive")
    if args.test_every < 2 or (args.gaussian_cap is not None and args.gaussian_cap < 1):
        parser.error("--test-every must be at least 2 and --gaussian-cap must be positive")
    scene, output = args.scene.absolute(), args.output.resolve()
    if not np.isfinite(args.depth_weight) or args.depth_weight < 0:
        parser.error("--depth-weight must be finite and nonnegative")
    if not 0 <= args.depth_confidence_quantile <= 1:
        parser.error("--depth-confidence-quantile must be between 0 and 1")
    if args.depth_confidence_quantile != 0.5 and (not args.depth_weight or args.depth_mode == "all-weighted"):
        parser.error("A custom confidence quantile requires uniform depth supervision")
    depth_dir = None
    if args.depth_weight:
        depth_dir = (args.depth_dir or scene / "camera_depths").resolve()
        if not depth_dir.is_dir():
            parser.error(f"Expected camera depths in {depth_dir}. Export them with --save_camera_depth "
                         "or train without depth supervision with --depth-weight 0.")
    elif args.depth_dir is not None:
        parser.error("--depth-dir requires a positive --depth-weight")
    mipnerf360 = scene.name in MIPNERF360
    if mipnerf360:
        cap, factor = MIPNERF360[scene.name]
    elif scene.name in CO3DV2:
        cap, factor = CO3DV2[scene.name], 1
    elif scene.name in CAPS:
        cap, factor = CAPS[scene.name], 2
    else:
        cap, factor = MCMCStrategy.cap_max, 1
    if args.gaussian_cap is not None:
        cap = args.gaussian_cap
    if args.pre_resized_images is not None:
        if factor == 1 or not args.pre_resized_images.is_dir():
            parser.error("--pre-resized-images requires a directory and a downsampling factor greater than 1")
        args.pre_resized_images = args.pre_resized_images.resolve()
    if args.vanilla_3dgs:
        if args.alignment_steps not in (None, 0) or args.depth_weight:
            parser.error("--vanilla-3dgs requires zero test pose alignment and zero depth weight")
        args.alignment_steps = 0
    elif args.alignment_steps is None:
        args.alignment_steps = 10_000 if scene.name in CAPS else 5000
    ranks = torch.cuda.device_count()
    if ranks < 1 or args.train_views < ranks or args.train_views % ranks or args.alignment_steps < 0:
        parser.error("Use at least one GPU, a positive training-view budget divisible by GPU count, and nonnegative alignment steps")
    if output.exists():
        parser.error("Use a new output directory")
    output.mkdir(parents=True)
    data_dir = output / "data"
    if mipnerf360:
        data_dir /= scene.name
    prepare_scene(scene, data_dir, factor, args.pre_resized_images)
    cfg = trainer.Config(
        data_dir=str(data_dir), result_dir=str(output), data_factor=factor, test_every=args.test_every,
        normalize_world_space=False, disable_viewer=True, disable_video=True,
        max_steps=args.train_views, eval_steps=[], save_steps=[],
        pose_opt=not (args.fixed_train_poses or args.vanilla_3dgs),
        pose_opt_lr=args.pose_lr, pose_opt_reg=0,
        depth_loss=depth_dir is not None, depth_lambda=args.depth_weight,
        packed=False, antialiased=args.antialiased,
    )
    if args.vanilla_3dgs:
        cfg.strategy = CappedDefaultStrategy(verbose=True)
    else:
        cfg.init_opa = 0.5
        cfg.init_scale = 0.1
        cfg.opacity_reg = cfg.scale_reg = 0.01
        cfg.strategy = (CappedDefaultStrategy(refine_stop_iter=25000, verbose=True)
                        if args.classic_densification else MCMCStrategy(verbose=True))
    # Preload the CUDA extension in one process before gsplat spawns the ranks.
    from gsplat.cuda._backend import _C

    if _C is None:
        raise RuntimeError("gsplat CUDA extension is unavailable")
    start = perf_counter()
    cli(training_worker, (cfg, cap, depth_dir, args.depth_mode, args.depth_confidence_quantile))
    finish(cfg, ranks, args.alignment_steps, perf_counter() - start, args.reference,
           args.depth_mode, args.depth_confidence_quantile, args.vanilla_3dgs)


if __name__ == "__main__":
    main()
