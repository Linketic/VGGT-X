"""Experimental fixed-camera depth corrections for the paired benchmark."""

import cv2
import numpy as np

from utils.ga_tracks import collect_klt_tracks
from utils.pose_depth import _Scene, _ga_depth_matches


def _project(points, frames, extrinsic, intrinsic):
    camera = np.einsum('nij,nj->ni', extrinsic[frames, :3, :3], points) + extrinsic[frames, :3, 3]
    homogeneous = np.einsum('nij,nj->ni', intrinsic[frames], camera)
    return homogeneous[:, :2] / np.maximum(homogeneous[:, 2:], 1e-8), camera[:, 2]


def _anchor_samples(images, source, extrinsic, names):
    # TNT's cached model order is shuffled; optical flow needs nearby frames.
    order = sorted(range(len(names)), key=lambda i: (len(names[i]), names[i]))
    tracks = collect_klt_tracks(images[order])
    frames, groups, pixels, targets = [], [], [], []
    for group, track in enumerate(tracks):
        frame = np.array([order[i] for i, _ in track])
        uv = np.stack([xy for _, xy in track])
        k = source.K[frame]
        rays = np.column_stack(((uv - k[:, :2, 2]) / k[:, (0, 1), (0, 1)], np.ones(len(frame))))
        rays = np.einsum('nij,nj->ni', source.poses[frame, :3, :3], rays)
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        if (rays @ rays.T).min() > np.cos(np.deg2rad(3)):
            continue
        centers = source.poses[frame, :3, 3]
        blocks = np.eye(3) - rays[:, :, None] * rays[:, None, :]
        rhs = np.einsum('nij,nj->ni', blocks, centers)
        system, vector = blocks.sum(0), rhs.sum(0)
        try:
            point = np.linalg.solve(system, vector)
            held = np.linalg.solve(system - blocks, (vector - rhs)[..., None])[..., 0]
        except np.linalg.LinAlgError:
            continue
        xy, z = _project(np.broadcast_to(point, (len(frame), 3)), frame, extrinsic, source.K)
        held_xy, held_z = _project(held, frame, extrinsic, source.K)
        if ((held_z <= 0).any() or (z <= 0).any() or (np.linalg.norm(xy - uv, axis=1) > 1.5).any()
                or (np.linalg.norm(held_xy - uv, axis=1) > 2).any() or (abs(held_z / z - 1) > 0.04).any()):
            continue
        frames.extend(frame)
        groups.extend([group] * len(frame))
        pixels.extend(uv)
        targets.extend(held_z)
    return np.asarray(frames, int), np.asarray(groups, int), np.asarray(pixels).reshape(-1, 2), np.asarray(targets)


def _pair_samples(source, extrinsic, matches, names):
    data = _ga_depth_matches(source, matches, names) if matches is not None else None
    if data is None:
        return np.empty(0, int), np.empty(0, int), np.empty((0, 2)), np.empty(0)
    records = []
    for left, right in [('a', 'b'), ('b', 'a')]:
        a, b = data[left], data[right]
        ray, other_ray = data['ray_' + left], data['ray_' + right]
        k = source.K[a]
        uv = ray[:, :2] * k[:, (0, 1), (0, 1)] + k[:, :2, 2]
        camera = other_ray * data['d_' + right][:, None]
        world = np.einsum('nij,nj->ni', source.poses[b, :3, :3], camera) + source.poses[b, :3, 3]
        reproj, z = _project(world, a, extrinsic, source.K)
        baseline = np.linalg.norm(source.poses[a, :3, 3] - source.poses[b, :3, 3], axis=1)
        good = (z > 0) & (baseline > 0.02 * z) & (np.linalg.norm(reproj - uv, axis=1) < 2)
        world_ray = np.einsum('nij,nj->ni', source.poses[a, :3, :3], ray)
        directions = world - source.poses[b, :3, 3]
        sine = np.linalg.norm(np.cross(world_ray, directions), axis=1) / np.maximum(
            np.linalg.norm(world_ray, axis=1) * np.linalg.norm(directions, axis=1), 1e-8)
        good &= sine > np.sin(np.deg2rad(2))
        records.append((a[good], data['edge_id'][good], uv[good], z[good]))
    return tuple(np.concatenate(fields) for fields in zip(*records))


def _fit_local_field(source, samples):
    frames, groups, uv, z = samples
    refined = source.depth.copy()
    if not len(frames):
        return refined, 0
    holdout = np.random.default_rng(29).random(groups.max() + 1) < 0.3
    order = np.argsort(frames, kind='stable')
    yy, xx = np.indices((source.h, source.w))
    regions = (yy * 9 // source.h) * 16 + xx * 16 // source.w
    taper = np.sin(np.pi * ((yy * 9 / source.h) % 1)) * np.sin(np.pi * ((xx * 16 / source.w) % 1))
    cells = 0
    for i, ids in enumerate(np.split(order, np.searchsorted(frames[order], np.arange(1, source.count)))):
        if not len(ids):
            continue
        x, y = np.rint(uv[ids]).astype(int).T
        inside = (x >= 0) & (x < source.w) & (y >= 0) & (y < source.h)
        ids, x, y = ids[inside], x[inside], y[inside]
        frame = source.frame(i)
        not_edge = ~cv2.dilate(frame['edge'].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        valid = frame['valid'] & not_edge
        ok = valid[y, x] & (taper[y, x] >= 0.25) & (z[ids] > 0)
        ratio = np.log(z[ids] / np.maximum(frame['depth'][y, x], 1e-8))
        ok &= np.isfinite(ratio) & (abs(ratio) < 0.12)
        ids, x, y, ratio = ids[ok], x[ok], y[ok], ratio[ok]
        region, w = regions[y, x], taper[y, x]
        for j in np.unique(region):
            in_cell = region == j
            train = in_cell & ~holdout[groups[ids]]
            test = in_cell & holdout[groups[ids]]
            if train.sum() < 6 or test.sum() < 3 or len(np.unique(groups[ids][train])) < 2:
                continue
            depths = frame['depth'][y[train], x[train]]
            median = np.median(depths)
            if (abs(depths / median - 1) > 0.08).any():
                continue
            step = np.clip(0.7 * np.median(ratio[train] / w[train]), -0.02, 0.02)
            same = abs(frame['depth'][y, x] / median - 1) <= 0.08
            test &= same
            if test.sum() < 3:
                continue
            before = np.quantile(abs(ratio[test]), [0.5, 0.9])
            after = np.quantile(abs(ratio[test] - step * w[test]), [0.5, 0.9])
            if before[0] - after[0] < 0.001 or after[1] > before[1]:
                continue
            update = valid & (regions == j) & (abs(frame['depth'] / median - 1) <= 0.08)
            refined[i, update] *= np.exp(step * taper[update])
            cells += 1
    return refined, cells


def local_depth_candidates(images, extrinsic, intrinsic, depth, confidence, matches, names):
    w2c = np.tile(np.eye(4, dtype=np.float32), (len(images), 1, 1))
    w2c[:, :3] = extrinsic
    source = _Scene(images.float(), depth[..., 0], confidence, np.linalg.inv(w2c), intrinsic)
    for name, sampler, args in [('local', _pair_samples, (source, extrinsic, matches, names)),
                                ('anchor', _anchor_samples, (images, source, extrinsic, names))]:
        samples = sampler(*args)
        result, cells = _fit_local_field(source, samples)
        yield f'ga_track_{name}', result[..., None] if cells else depth, dict(samples=len(samples[0]), cells=cells)
