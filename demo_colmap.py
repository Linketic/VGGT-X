# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import random
import numpy as np
import glob
import math
import os
import pickle
import re
import torch
import torch.nn.functional as F

# Configure CUDA settings
torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False

import argparse
import trimesh
import utils.opt as opt_utils
import utils.colmap as colmap_utils
from tqdm import tqdm
from pathlib import Path
from datetime import datetime
from utils.metric_torch import evaluate_auc, evaluate_pcd, write_evaluation_results
from utils.ga_tracks import ga_track_refinement

from vggt.utils.load_fn import load_and_preprocess_images_ratio
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map
from vggt.utils.helper import create_pixel_coordinate_grid, randomly_limit_trues
from vggt.dependency.np_to_pycolmap import batch_np_matrix_to_pycolmap_wo_track


torch._dynamo.config.accumulated_cache_size_limit = 512


def run_VGGT(images, device, dtype, chunk_size, checkpoint=None):
    from vggt.models.vggt import VGGT

    # images: [B, 3, H, W]

    # Run VGGT for camera and depth estimation
    model = VGGT(chunk_size=chunk_size)
    _URL = "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt"
    state = (torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True) if checkpoint else
             torch.hub.load_state_dict_from_url(_URL, map_location="cpu", weights_only=True))
    model.load_state_dict(state)
    del state
    model.eval()
    model = model.to(device).to(dtype)
    model.track_head = None
    model.point_head = None  # COLMAP export unprojects the depth head output.
    print(f"Model loaded")

    with torch.no_grad():
        predictions = model(images.to(device, dtype), verbose=True)
        extrinsic, intrinsic = pose_encoding_to_extri_intri(predictions['pose_enc'], images.shape[-2:])
        extrinsic = extrinsic.squeeze(0).cpu().numpy()
        intrinsic = intrinsic.squeeze(0).cpu().numpy()
        depth_map = predictions['depth'].squeeze(0).cpu().numpy()
        depth_conf = predictions['depth_conf'].squeeze(0).cpu().numpy()
    
    return extrinsic, intrinsic, depth_map, depth_conf

def run_omega(images, device, checkpoint, cp_size, sp_size):
    import torch.distributed as dist
    from vggt_omega import OmegaParallel, VGGTOmega
    from vggt_omega.utils.pose_enc import encoding_to_camera

    parallel = None
    if cp_size * sp_size > 1:
        dist.init_process_group("nccl")
    try:
        if dist.is_initialized():
            parallel = OmegaParallel(cp_size=cp_size, sp_size=sp_size)
        model = VGGTOmega().eval()
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True))
        model.to(device)
        with torch.inference_mode():
            predictions = model(images.to(device) if parallel is None else images, parallel=parallel)
            if parallel is not None and parallel.rank != 0:
                return None
            extrinsic, intrinsic = encoding_to_camera(predictions["pose_enc"], images.shape[-2:])
            return tuple(t.squeeze(0).cpu().numpy() for t in
                         (extrinsic, intrinsic, predictions["depth"], predictions["depth_conf"]))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="VGGT Demo")
    parser.add_argument("--scene_dir", type=str, required=True, help="Directory containing the scene images")
    parser.add_argument("--post_fix", default="_vggt_x", help="Suffix appended to the scene's parent directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--optimization", choices=("ga",), default="ga",
                        help="Global camera alignment followed by prediction-anchored track refinement (default)")
    parser.add_argument("--save_depth", action="store_true", default=False, help="If save depth")
    parser.add_argument("--save_camera_depth", action="store_true",
                        help="Export camera-space Z depth and confidence for gsplat supervision")
    parser.add_argument("--chunk_size", type=int, default=256, help="Chunk size for frame-wise operation in VGGT")
    parser.add_argument("--total_frame_num", type=int, default=None, help="Number of frames to reconstruct")
    parser.add_argument("--shuffle_input", action="store_true",
                        help="Shuffle inputs without a reference images.bin, preserving COLMAP export order")
    ga = parser.add_argument_group("Global alignment and track refinement")
    ga.add_argument("--max_query_pts", type=int, help="XFeat query budget (default: 4096, or 2048 for 500+ frames)")
    ga.add_argument("--ga_match_batch_size", type=int, default=128, help="XFeat pair batch size")
    ga.add_argument("--ga_temporal_pairs", action="store_true",
                    help="Limit GA pairs on long videos to multi-scale temporal neighbors within 30 degrees")
    ga.add_argument("--ga_iterations", type=int, default=300, help="Epipolar alignment iterations")
    ga.add_argument("--ga_lr", type=float, help="Initial epipolar learning rate (default: adaptive)")
    ga.add_argument("--ga_lr_end", type=float, help="Final epipolar learning rate (default: initial rate / 10)")
    ga.add_argument("--no_ga_tracks", action="store_true", help="Use epipolar alignment only, without KLT translation refinement")
    ga.add_argument("--ga_track_prior", type=float, default=8000.0,
                    help="Residual weight toward raw predicted camera centers (0 disables the prior)")
    ga.add_argument("--ga_track_iterations", type=int, default=8, help="Robust track solver iterations")
    ga.add_argument("--ga_track_max_features", type=int, default=280, help="New KLT features per frame")
    ga.add_argument("--ga_track_max_views", type=int, default=10, help="Maximum views per KLT track (at least 3)")
    parser.add_argument("--max_points_for_colmap", type=int, default=500000, help="Maximum number for colmap point cloud")
    parser.add_argument("--ga_points", action="store_true",
                        help="Seed COLMAP from unique pixels matched by GA with correspondence weight > 0.3")
    parser.add_argument("--shared_camera", action="store_true", help="Share intrinsics during GA; export one camera per image")
    parser.add_argument("--model", choices=("omega", "vggt"), default="omega", help="Reconstruction model (default: omega)")
    parser.add_argument("--vggt_checkpoint", type=Path, help="Local VGGT checkpoint (default: official VGGT-1B download)")
    parser.add_argument(
        "--omega_checkpoint",
        type=Path,
        default=Path(__file__).resolve().parent / "checkpoints" / "vggt_omega_1b_512.pt",
        help="Local VGGT-Omega checkpoint (default: checkpoints/vggt_omega_1b_512.pt in the repository)",
    )
    parser.add_argument("--omega_cp", type=int, default=1, help="MagiAttention context-parallel size")
    parser.add_argument("--omega_sp", type=int, default=1, help="Ulysses sequence-parallel size")
    args = parser.parse_args(argv)
    if not args.post_fix or "/" in args.post_fix:
        parser.error("--post_fix must be a nonempty suffix without a slash")
    for name in ("max_query_pts", "ga_match_batch_size", "ga_iterations", "ga_track_iterations",
                 "ga_track_max_features", "ga_track_max_views", "max_points_for_colmap", "chunk_size", "total_frame_num"):
        value = getattr(args, name)
        if value is not None and value < (3 if name == "ga_track_max_views" else 1):
            parser.error(f"--{name} must be at least {3 if name == 'ga_track_max_views' else 1}")
    for name in ("ga_lr", "ga_lr_end", "ga_track_prior"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value < 0 or (
            value == 0 and name == "ga_lr"
        )):
            parser.error(f"invalid value for --{name}")
    if min(args.omega_cp, args.omega_sp) < 1:
        parser.error("--omega_cp and --omega_sp must be positive")
    if 16 % args.omega_sp:
        parser.error("--omega_sp must divide the 16 VGGT-Omega attention heads")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if args.omega_cp * args.omega_sp != world_size:
        parser.error("torchrun world size must equal --omega_cp * --omega_sp")
    if args.model == "vggt" and world_size > 1:
        parser.error("CP/SP inference requires --model omega")
    if args.model == "omega" and not args.omega_checkpoint.is_file():
        parser.error(f"VGGT-Omega checkpoint not found at {args.omega_checkpoint}. "
                     "Download vggt_omega_1b_512.pt or pass its path with --omega_checkpoint.")
    if args.vggt_checkpoint is not None and (args.model != "vggt" or not args.vggt_checkpoint.is_file()):
        parser.error("--vggt_checkpoint requires --model vggt and a local checkpoint file")
    return args


def ga_point_mask(matches, names, depth):
    """Select both endpoints of reliable correspondences in the depth-map grid."""
    if matches is None:
        raise ValueError("GA point selection requires image correspondences")
    _, height, width = depth.shape[:3]
    selected = np.zeros((len(names), height, width), dtype=bool)
    frame_by_name = {name: frame for frame, name in enumerate(names)}
    weights = matches["corr_weights"].numpy()[..., 0]
    for side in ("i", "j"):
        frames = np.array([frame_by_name[name] for name in matches[f"image_names_{side}"]])
        pixels = matches[f"corr_points_{side}"].numpy()
        for start in range(0, len(frames), 1024):
            end = start + 1024
            batch_weights = weights[start:end]
            pairs, points = np.nonzero(np.isfinite(batch_weights) & (batch_weights > 0.3))
            xy = pixels[start:end][pairs, points]
            valid = np.isfinite(xy).all(axis=1) & (xy >= 0).all(axis=1)
            valid &= (xy[:, 0] < width) & (xy[:, 1] < height)
            x, y = np.rint(xy[valid]).astype(np.intp).T
            in_bounds = (x < width) & (y < height)
            selected[frames[start:end][pairs[valid][in_bounds]], y[in_bounds], x[in_bounds]] = True
    depth = depth.reshape(selected.shape)
    selected &= np.isfinite(depth) & (depth > 0)
    if not selected.any():
        raise ValueError("No valid depth pixels passed the GA correspondence weight threshold")
    return selected


def align_cameras(args, images, extrinsic, intrinsic, depth, confidence, names, paths, output, device,
                  *, return_matches=False):
    raw_poses = extrinsic
    max_query = args.max_query_pts or (4096 if len(images) < 500 else 2048)
    checkpoint = args.omega_checkpoint if args.model == "omega" else args.vggt_checkpoint

    def identity(path):
        path = Path(path).resolve()
        stat = path.stat()
        return [str(path), stat.st_size, stat.st_mtime_ns]

    signature = dict(version=1, model=args.model, checkpoint=identity(checkpoint) if checkpoint else None,
                     images=[identity(path) for path in paths], shape=list(images.shape[-2:]),
                     max_query_pts=max_query, batch_size=args.ga_match_batch_size,
                     seed=args.seed, cp=args.omega_cp, sp=args.omega_sp)
    if args.ga_temporal_pairs:
        signature["temporal_pairs"] = True
    path = Path(output) / "matches.pt"
    matches = None
    if len(images) >= 2:
        if path.is_file():
            try:
                cached = torch.load(path, map_location="cpu", weights_only=True)
                if cached.get("signature") == signature:
                    matches = cached["matches"]
            except (OSError, RuntimeError, EOFError, ValueError, pickle.UnpicklingError):
                print(f"Ignoring incompatible match cache: {path}")
        if matches is None:
            pairs = None
            if args.ga_temporal_pairs:
                # Frame order may have been shuffled for Omega. Use chronological indices for XFeat.
                order = np.argsort(names)
                rotations = extrinsic[order, :3, :3]
                pairs = []
                for gap in (1, 2, 4, 8, 16, 32, 64, 128):
                    if gap >= len(order):
                        break
                    trace = np.einsum("nij,nij->n", rotations[:-gap], rotations[gap:])
                    for index in np.flatnonzero(trace > 1 + 2 * math.cos(math.radians(30))):
                        pairs.append((int(order[index]), int(order[index + gap])))
            matches = opt_utils.extract_matches(extrinsic, intrinsic, images, confidence, names,
                                                max_query, batch_size=args.ga_match_batch_size, image_pairs=pairs)
            if matches is not None:
                matches = dict(matches, image_names_i=list(map(str, matches["image_names_i"])),
                               image_names_j=list(map(str, matches["image_names_j"])))
                torch.save(dict(signature=signature, matches=matches), path)
        if matches is not None:
            extrinsic, intrinsic = opt_utils.pose_optimization(
                matches, extrinsic, intrinsic, images, depth, confidence, names,
                device=device, shared_intrinsics=args.shared_camera, niter=args.ga_iterations,
                lr_base=args.ga_lr, lr_end=args.ga_lr_end,
            )

    if args.no_ga_tracks:
        print("GA track refinement: {'enabled': False, 'accepted': False}")
        return (extrinsic, intrinsic, matches) if return_matches else (extrinsic, intrinsic)

    # Preserve the inference order, but use adjacent filenames for optical flow.
    order = sorted(range(len(images)), key=lambda i: [
        int(part) if part.isdigit() else part for part in re.split(r"(\d+)", names[i].casefold())
    ])
    diagnostics = {}
    tracked = ga_track_refinement(
        images[order], extrinsic[order], intrinsic[order], prior=args.ga_track_prior, prior_poses=raw_poses[order],
        max_features=args.ga_track_max_features, max_views=args.ga_track_max_views,
        iterations=args.ga_track_iterations, diagnostics=diagnostics,
    )
    print(f"GA track refinement: {diagnostics}")
    result = tracked[np.argsort(order)], intrinsic
    return (*result, matches) if return_matches else result

def scene_output_dir(scene_dir, suffix):
    scene = os.path.normpath(scene_dir)
    if os.path.basename(scene) in (".", ".."):
        scene = os.path.abspath(scene)
    parent, name = os.path.split(scene)
    return os.path.join(parent + suffix, name)


def demo_fn(args):
    # Print configuration
    print("Arguments:", vars(args))

    target_scene_dir = scene_output_dir(args.scene_dir, args.post_fix)
    os.makedirs(target_scene_dir, exist_ok=True)

    # Set seed for reproducibility
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)  # for multi-GPU
    print(f"Setting seed as: {args.seed}")

    # Set device and dtype
    if args.model == "omega":
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print(f"Using dtype: {dtype}")

    # Get image paths and preprocess them
    image_dir = os.path.join(args.scene_dir, "images")
    images_gt_updated = None
    if os.path.exists(os.path.join(args.scene_dir, "sparse/0/images.bin")):
        print("Using order of ground truth images from COLMAP sparse reconstruction")
        images_gt = colmap_utils.read_images_binary(os.path.join(args.scene_dir, "sparse/0/images.bin"))
        if args.total_frame_num is not None and args.total_frame_num > len(images_gt):
            raise ValueError(f"Requested {args.total_frame_num} frames, but only {len(images_gt)} are registered")
        
        images_gt = dict(list(images_gt.items())[:args.total_frame_num])
        images_gt_keys = list(images_gt.keys())

        random.shuffle(images_gt_keys)
        images_gt_updated = {id: images_gt[id] for id in list(images_gt_keys)}
        image_path_list = [os.path.join(image_dir, images_gt_updated[id].name) for id in images_gt_updated.keys()]

        inverse_idx = [images_gt_keys.index(key) for key in sorted(list(images_gt.keys()))]
    else:
        image_path_list = sorted(glob.glob(os.path.join(image_dir, "*")))[:args.total_frame_num]
        if not image_path_list:
            raise ValueError(f"No images found in {image_dir}")
        inverse_idx = list(range(len(image_path_list)))
        if args.shuffle_input:
            order = inverse_idx.copy()
            random.shuffle(order)
            image_path_list = [image_path_list[i] for i in order]
            inverse_idx = np.argsort(order).tolist()

    base_image_path_list = [os.path.basename(path) for path in image_path_list]
    base_image_path_list_inv = [base_image_path_list[i] for i in inverse_idx]

    img_load_resolution, patch_size = (512, 16) if args.model == "omega" else (518, 14)
    images, original_coords = load_and_preprocess_images_ratio(image_path_list, img_load_resolution, patch_size)
    print(f"Loaded {len(images)} images from {image_dir}")

    torch.cuda.reset_peak_memory_stats()
    start_time = datetime.now()

    if args.model == "omega":
        reconstruction_inputs = run_omega(images, device, args.omega_checkpoint, args.omega_cp, args.omega_sp)
        if reconstruction_inputs is None:
            return
        extrinsic, intrinsic, depth_map, depth_conf = reconstruction_inputs
    else:
        extrinsic, intrinsic, depth_map, depth_conf = run_VGGT(images, device, dtype, args.chunk_size, args.vggt_checkpoint)

    original_coords = original_coords.to(device)
    images = images.to(device)
    
    extrinsic, intrinsic, matches = align_cameras(
        args, images, extrinsic, intrinsic, depth_map, depth_conf,
        base_image_path_list, image_path_list, target_scene_dir, device,
        return_matches=True,
    )
    point_mask = ga_point_mask(matches, base_image_path_list, depth_map) if args.ga_points else None
    del matches

    end_time = datetime.now()
    peak_mem_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0

    conf_thres_value = np.percentile(depth_conf, 0.5)
    print(f"Using confidence threshold: {conf_thres_value}")
    shared_camera = False  # in colmap result saving, we do not support shared camera
    camera_type = "PINHOLE"  # in colmap result saving, we only support PINHOLE camera

    c = 2.5  # scale factor for better reconstruction, hard-coded here
    extrinsic[:, :3, 3] *= c
    depth_map *= c
    points_3d = unproject_depth_map_to_point_map(depth_map, extrinsic, intrinsic)

    if images_gt_updated is not None and os.path.exists(os.path.join(args.scene_dir, "sparse/0/points3D.bin")):
        print("Found ground truth colmap results, evaluating reconstruction quality")
        pcd_gt = colmap_utils.read_points3D_binary(os.path.join(args.scene_dir, "sparse/0/points3D.bin"))

        translation_gt = torch.tensor([image.tvec for image in images_gt_updated.values()], device=device)
        rotation_gt = torch.tensor([colmap_utils.qvec2rotmat(image.qvec) for image in images_gt_updated.values()], device=device)

        # gt w2c
        gt_se3 = torch.eye(4, device=device).unsqueeze(0).repeat(len(images_gt_updated), 1, 1)
        gt_se3[:, :3, :3] = rotation_gt
        gt_se3[:, 3, :3] = translation_gt

        # pred w2c
        pred_se3 = torch.eye(4, device=device).unsqueeze(0).repeat(len(images_gt_updated), 1, 1)
        pred_se3[:, :3, :3] = torch.tensor(extrinsic[:, :3, :3], device=device)
        pred_se3[:, 3, :3] = torch.tensor(extrinsic[:, :3, 3], device=device)

        auc_results, _, scale, R, t = evaluate_auc(pred_se3, gt_se3, device, return_aligned=True)
        points_3d_transformed = scale * (points_3d @ R.T) + t.T
        pcd_results = evaluate_pcd(
            pcd_gt, points_3d_transformed, depth_conf, images,
            images_gt_updated, original_coords,
            img_load_resolution, conf_thresh=1.5 if depth_conf.max() > 1.5 else conf_thres_value,
        )

        write_evaluation_results(target_scene_dir, len(images_gt_updated), auc_results, pcd_results,
                                 (end_time - start_time).total_seconds(), peak_mem_mb)
    else:
        print("Skipping evaluation without both reference images.bin and points3D.bin")

    if args.save_camera_depth:
        depth_dir = Path(target_scene_dir) / "camera_depths"
        depth_dir.mkdir(parents=True, exist_ok=True)
        for name, depth, confidence in zip(base_image_path_list, depth_map, depth_conf):
            np.savez_compressed(depth_dir / f"{name}.npz",
                                depth=depth.squeeze().astype(np.float32),
                                confidence=confidence.squeeze().astype(np.float32))

    if args.save_depth:
        # save depth_map and depth_conf as .npy files
        target_depth_dir = os.path.join(target_scene_dir, "estimated_depths")
        target_conf_dir = os.path.join(target_scene_dir, "estimated_confs")
        os.makedirs(target_depth_dir, exist_ok=True)
        os.makedirs(target_conf_dir, exist_ok=True)

        for idx, image_path in tqdm(enumerate(image_path_list), desc="Saving depth maps and confidences"):
            inverse_depth_map = 1 / (depth_map[idx] + 1e-8)  # Avoid division by zero
            normalized_inverse_depth_map = (inverse_depth_map - inverse_depth_map.min()) / (inverse_depth_map.max() - inverse_depth_map.min())
            depth_map_path = os.path.join(target_depth_dir, f"{os.path.basename(image_path)}.npy")
            depth_conf_path = os.path.join(target_conf_dir, f"{os.path.basename(image_path)}.npy")
            np.save(depth_map_path, normalized_inverse_depth_map.squeeze())
            np.save(depth_conf_path, depth_conf[idx].squeeze())

    num_frames, height, width, _ = points_3d.shape
    image_size = np.array([width, height])

    points_rgb = F.interpolate(
        images, size=(depth_map.shape[1], depth_map.shape[2]), mode="bilinear", align_corners=False
    )
    points_rgb = (points_rgb.cpu().numpy() * 255).astype(np.uint8)
    points_rgb = points_rgb.transpose(0, 2, 3, 1)

    # (S, H, W, 3), with x, y coordinates and frame indices
    points_xyf = create_pixel_coordinate_grid(num_frames, height, width)

    if point_mask is None:
        point_mask = depth_conf >= conf_thres_value
    conf_mask = randomly_limit_trues(point_mask, args.max_points_for_colmap)
    print(f"Exporting {np.count_nonzero(conf_mask)} COLMAP initialization points", flush=True)

    points_3d = points_3d[conf_mask]
    points_xyf = points_xyf[conf_mask]
    points_rgb = points_rgb[conf_mask]
    points_xyf[:, 2] = np.argsort(inverse_idx)[points_xyf[:, 2].astype(int)]

    print("Converting to COLMAP format")
    reconstruction = batch_np_matrix_to_pycolmap_wo_track(
        points_3d,
        points_xyf,
        points_rgb,
        extrinsic[inverse_idx],
        intrinsic[inverse_idx],
        image_size,
        shared_camera=shared_camera,
        camera_type=camera_type,
    )

    reconstruction_resolution = (depth_map.shape[2], depth_map.shape[1])

    reconstruction = colmap_utils.rename_colmap_recons_and_rescale_camera(
        reconstruction,
        base_image_path_list_inv,
        original_coords.cpu().numpy()[inverse_idx],
        img_size=reconstruction_resolution,
        shift_point2d_to_original_res=True,
        shared_camera=shared_camera,
    )

    # Link source files without copying the reference reconstruction.
    for item in os.listdir(args.scene_dir):
        if item != "sparse" and not item.endswith("results.txt"):
            src = os.path.join(args.scene_dir, item)
            dst = os.path.join(target_scene_dir, item)
            if os.path.isdir(src):
                os.makedirs(dst, exist_ok=True)
                for file in os.listdir(src):
                    if not os.path.exists(os.path.join(dst, file)):
                        os.symlink(os.path.abspath(os.path.join(src, file)), os.path.abspath(os.path.join(dst, file)))
            else:
                if not os.path.exists(dst):
                    os.symlink(os.path.abspath(src), os.path.abspath(dst))

    print(f"Saving reconstruction to {target_scene_dir}/sparse/0")
    sparse_reconstruction_dir = os.path.join(target_scene_dir, "sparse/0")
    os.makedirs(sparse_reconstruction_dir, exist_ok=True)
    reconstruction.write(sparse_reconstruction_dir)

    # Save point cloud for fast visualization
    trimesh.PointCloud(points_3d, colors=points_rgb).export(os.path.join(target_scene_dir, "sparse/points.ply"))

    return True


if __name__ == "__main__":
    args = parse_args()
    demo_fn(args)
