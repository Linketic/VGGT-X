"""Experimental fixed-camera photometric search around predicted inverse depth."""

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from utils.pose_depth import _Scene, _ga_depth_matches


def _pool(value):
    return F.avg_pool2d(value[:, None], 5, 1, 2)[:, 0]


def _view_cost(source, target, world, original, intrinsic):
    h, w = original.shape
    matrix, features = target
    camera = world @ matrix[:3, :3] + matrix[3, :3]
    z = camera[..., 2]
    uv = camera[..., :2] / z.clamp_min(1e-8)[..., None]
    uv = uv * intrinsic.diag()[:2] + intrinsic[:2, 2]
    grid = uv * uv.new_tensor([2 / (w - 1), 2 / (h - 1)]) - 1
    observed = F.grid_sample(features[None].expand(len(world), -1, -1, -1), grid, align_corners=True)
    image, depth, valid = observed[:, :3], observed[:, 3], observed[:, 4]
    disagreement = (z / depth.clamp_min(1e-8) - 1).abs()
    visible = (valid > 0.999) & (z > 0) & (disagreement < 0.10)
    parallax = (uv[-2] - uv[-1]).norm(dim=-1) >= 1.0
    # Compare local, mean-subtracted colors to tolerate exposure offsets.
    centered = image - F.avg_pool2d(image, 5, 1, 2)
    cost = _pool((centered - source).abs().mean(1))
    valid_patch = (F.avg_pool2d(visible[:, None].float(), 9, 1, 4)[:, 0] > 0.999) & parallax
    return cost, valid_patch


@torch.inference_mode()
def refine_inverse_depth(images, extrinsic, intrinsic, depth, confidence, matches, names):
    info = dict(accepted=False, searched_pixels=0, proposed_pixels=0, changed_pixels=0)
    if matches is None or min(images.shape[-2:]) < 9 or len(images) < 5:
        return depth, info
    w2c = np.tile(np.eye(4, dtype=np.float32), (len(images), 1, 1))
    w2c[:, :3] = extrinsic
    poses = np.linalg.inv(w2c)
    source = _Scene(images.float(), depth[..., 0], confidence, poses, intrinsic)
    graph = _ga_depth_matches(source, matches, names)
    if graph is None:
        return depth, info
    neighbors = [[] for _ in images]
    _, indices = np.unique(graph['edge_id'], return_index=True)
    for a, b in zip(graph['a'][indices], graph['b'][indices]):
        neighbors[a].append(b)
        neighbors[b].append(a)
    dev = images.device
    k = torch.as_tensor(intrinsic, device=dev)
    centers = poses[:, :3, 3]
    yy, xx = torch.meshgrid(torch.arange(source.h, device=dev), torch.arange(source.w, device=dev), indexing='ij')
    xy = torch.stack([xx, yy], -1)
    offsets = torch.tensor([0, -0.02, 0.02, -0.04, 0.04, -0.06, 0.06], device=dev)
    z = torch.as_tensor(depth[..., 0], device=dev)
    mask = torch.as_tensor(np.stack([
        f['valid'] & ~cv2.dilate(f['edge'].astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
        for f in source.frames
    ]), device=dev)
    result = depth.copy()
    for i, choices in enumerate(neighbors):
        views = []
        median = np.median(source.depth[i][source.frame(i)['valid']]) if source.frame(i)['valid'].any() else 0
        if median <= 0:
            continue
        for j in dict.fromkeys(choices):
            if np.linalg.norm(centers[[i, *views]] - centers[j], axis=1).min() >= 0.015 * median:
                views.append(j)
            if len(views) == 8:
                break
        if len(views) < 4:
            continue
        original = torch.where(mask[i], z[i], 0)
        image = images[i:i + 1].float()
        centered = image - F.avg_pool2d(image, 5, 1, 2)
        eligible = mask[i] & (_pool(centered.abs().mean(1))[0] > 0.012)
        ray = (xy - k[i, :2, 2]) / k[i].diag()[:2]
        rays = torch.cat([ray, torch.ones_like(ray[..., :1])], -1)
        candidates = original / (1 + offsets[:, None, None])
        world = (candidates[..., None] * rays) @ torch.as_tensor(poses[i, :3, :3].T, device=dev)
        world += torch.as_tensor(centers[i], device=dev)
        sums = torch.zeros_like(candidates)
        counts = torch.zeros_like(candidates, dtype=torch.int16)
        held = []
        for n, j in enumerate(views):
            target = torch.cat([images[j].float(), torch.where(mask[j], z[j], 0)[None], mask[j][None].float()])
            matrix = torch.as_tensor(w2c[j].T, device=dev)
            cost, ok = _view_cost(centered, (matrix, target), world, original, k[j])
            common = ok & ok[0]
            gain = cost[0] - cost
            if n % 2:
                held.append((gain, common))
            else:
                sums += torch.where(common, gain, 0)
                counts += common
        # Normalize by the baseline support, so dropping a view cannot increase the score.
        good = (counts >= 2) & (counts == counts[0])
        score = sums / counts[0].clamp_min(1) - offsets.abs()[:, None, None] * 0.015
        score = torch.where(good, score, -torch.inf)
        choice = score.argmax(0, keepdim=True)
        proposed = eligible & (score.gather(0, choice)[0] > 0.001)
        wins = torch.zeros_like(original, dtype=torch.int16)
        losses = torch.zeros_like(wins)
        for gain, common in held:
            comparable = common.gather(0, choice)[0]
            delta = gain.gather(0, choice)[0]
            wins += comparable & (delta > 0.001)
            losses += comparable & (delta < -0.001)
        accepted = proposed & (wins >= 2) & (losses == 0)
        # Suppress isolated winners without expanding updates across surfaces.
        accepted &= _pool(accepted[None].float())[0] >= 0.2
        picked = candidates.gather(0, choice)[0]
        result[i, ..., 0] = torch.where(accepted, picked, z[i]).cpu().numpy()
        counters = torch.stack([(eligible & good[0]).sum(), proposed.sum(), accepted.sum()]).tolist()
        for key, value in zip(('searched_pixels', 'proposed_pixels', 'changed_pixels'), counters):
            info[key] += value
    info['accepted'] = bool(info['changed_pixels'])
    return (result if info['accepted'] else depth), info
