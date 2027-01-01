"""Pairwise epipolar alignment ablations with a shared camera calibration."""

from concurrent.futures import ThreadPoolExecutor
import math
import time

import cv2
import numpy as np
import roma
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from utils.opt import cosine_schedule, get_default_lr, image_pair_candidates, match_image_pairs


def skew(v):
    x, y, z = v.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).unflatten(-1, (3, 3))


def fundamental(parameters, image_size, inverse_intrinsics=None):
    first, second, calibration = parameters.split((6, 6, 3), dim=-1)
    a, b = (roma.rotvec_to_rotmat(p[..., :3]) for p in (first, second))
    relative_rotation = b @ a.transpose(-1, -2)
    translation = (b @ (first[..., 3:] - second[..., 3:])[..., None])[..., 0]
    essential = skew(translation) @ relative_rotation
    essential = essential / torch.linalg.vector_norm(translation, dim=-1)[..., None, None].clamp_min(1e-8)
    if inverse_intrinsics is not None:
        left, right = inverse_intrinsics
        return right.transpose(-1, -2) @ essential @ left
    f = calibration[..., 0].exp().clamp(0.25 * math.hypot(*image_size), 10 * math.hypot(*image_size))
    cx, cy = (calibration[..., 1:] * calibration.new_tensor(image_size)).unbind(-1)
    z, one = torch.zeros_like(f), torch.ones_like(f)
    inv = torch.stack((1 / f, z, -cx / f, z, 1 / f, -cy / f, z, z, one), dim=-1).unflatten(-1, (3, 3))
    return inv.transpose(-1, -2) @ essential @ inv


def epipolar(matrix, a, b, derivative=False):
    """Signed symmetric epipolar distance in pixels and derivative with respect to F."""
    fb = b @ matrix
    fa = a @ matrix.transpose(-1, -2)
    numerator = (fa * b).sum(-1)
    inv_a = fb[..., :2].square().sum(-1).clamp_min(1e-16).reciprocal()
    inv_b = fa[..., :2].square().sum(-1).clamp_min(1e-16).reciprocal()
    multiplier = (inv_a + inv_b).sqrt()
    distance = numerator * multiplier
    if not derivative:
        return distance
    unit_a = torch.cat((fb[..., :2], torch.zeros_like(fb[..., :1])), dim=-1)
    unit_b = torch.cat((fa[..., :2], torch.zeros_like(fa[..., :1])), dim=-1)
    jacobian = (b[..., :, None] * a[..., None, :]) * multiplier[..., None, None]
    scale = numerator / multiplier
    jacobian -= (b[..., :, None] * unit_a[..., None, :]) * (scale * inv_a.square())[..., None, None]
    jacobian -= (unit_b[..., :, None] * a[..., None, :]) * (scale * inv_b.square())[..., None, None]
    return distance, jacobian.flatten(-2)


def verify_pair(points, width, height):
    if len(points) < 8:
        return None
    points = points.numpy()
    valid = np.isfinite(points).all(axis=1)
    valid &= ((points >= 0) & (points < (width, height, width, height))).all(axis=1)
    points = points[valid]
    if len(points) < 8:
        return None
    a, b = (np.ascontiguousarray(x) for x in np.split(points, 2, axis=1))
    try:
        matrix, mask = cv2.findFundamentalMat(
            a, b, cv2.USAC_MAGSAC, 3 * max(width, height) / 518, 0.999, 1000,
        )
    except cv2.error as error:
        if "!model.empty()" not in str(error):
            raise
        return None
    if matrix is None or mask is None or matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        return None
    mask = mask.ravel().astype(bool)
    if mask.sum() < 8:
        return None
    a, b = (np.pad(x[mask], ((0, 0), (0, 1)), constant_values=1) for x in (a, b))
    residual = epipolar(torch.from_numpy(matrix), torch.from_numpy(a).double(), torch.from_numpy(b).double()).numpy()
    sigma = max(float(1.4826 * np.median(np.abs(residual - np.median(residual)))), 0.5 * max(width, height) / 518)
    return a, b, sigma


@torch.no_grad()
def overlap_pairs(extrinsic, intrinsic, depth, device, budget):
    """Rank mutual overlap by visibility and depth agreement on a coarse image grid."""
    z = torch.as_tensor(depth[..., 0], device=device)
    r = torch.as_tensor(extrinsic[:, :3, :3], device=device)
    t = torch.as_tensor(extrinsic[:, :3, 3], device=device)
    k = torch.as_tensor(intrinsic, device=device)
    count, height, width = z.shape
    y, x = torch.meshgrid(*(torch.linspace(0.05, 0.95, 8, device=device) * (n - 1)
                            for n in (height, width)), indexing="ij")
    x, y = x.flatten(), y.flatten()
    uv = torch.stack((x, y, torch.ones_like(x)))
    camera = (torch.linalg.inv(k) @ uv) * z[:, y.round().long(), x.round().long()][:, None, :]
    world = r.transpose(1, 2) @ (camera - t[..., None])

    def directed(i, j):
        target = r[j] @ world[i] + t[j, :, None]
        projected = k[j] @ target
        positive = target[:, 2] > 0
        xy = projected[:, :2] / target[:, 2:3].clamp_min(1e-8)
        ix, iy = xy.nan_to_num().round().long().unbind(1)
        on_screen = positive & (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
        depth_target = z[j[:, None], iy.clamp(0, height - 1), ix.clamp(0, width - 1)]
        agreement = torch.minimum(depth_target, target[:, 2]) / torch.maximum(depth_target, target[:, 2]).clamp_min(1e-8)
        return torch.where(on_screen & (depth_target > 0), agreement, 0).nan_to_num().mean(1)

    pairs = torch.triu_indices(count, count, offset=1, device=device).T
    mutual = []
    for group in pairs.split(8192):
        i, j = group.unbind(1)
        mutual.append(torch.minimum(directed(i, j), directed(j, i)))
    if not mutual:
        return []
    scores = torch.cat(mutual).cpu().numpy()
    ranked = np.argsort(-scores, kind="stable")
    pairs = pairs.cpu().numpy()
    degree = np.zeros(count, dtype=int)
    selected = []
    for index in ranked:
        if scores[index] <= 0 or len(selected) == count * budget // 2:
            break
        a, b = pairs[index]
        if degree[a] < budget and degree[b] < budget:
            selected.append((int(a), int(b)))
            degree[a] += 1
            degree[b] += 1
    assert degree.max(initial=0) <= budget
    return sorted(selected)


def preparation(extrinsic, intrinsic, confidence, size, edges, device):
    r = torch.as_tensor(extrinsic[:, :3, :3], device=device)
    t = torch.as_tensor(extrinsic[:, :3, 3], device=device)
    center = -(r.transpose(-1, -2) @ t[..., None])[..., 0]
    origin = center.mean(0)
    scale = (center - origin).square().sum(1).mean().sqrt().clamp_min(1e-8)
    center = (center - origin) / scale
    n = len(extrinsic)
    i, j = np.array(edges).T
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    count, labels = connected_components(graph, directed=False)
    anchors = torch.as_tensor([np.flatnonzero(labels == k)[0] for k in range(count)], device=device)
    labels = torch.as_tensor(labels, device=device)
    anchor_centers = center[anchors][labels]

    conf = torch.as_tensor(confidence.mean(axis=(1, 2)), device=device)
    weight = conf / conf.sum()
    intr = torch.as_tensor(intrinsic, device=device)
    focal = weight @ ((intr[:, 0, 0] + intr[:, 1, 1]) / 2)
    pp = weight @ (intr[:, :2, 2] / intr.new_tensor(size))
    initial = torch.cat((torch.cat((roma.rotmat_to_rotvec(r), center), dim=1).flatten(), focal.log()[None], pp))
    fixed = (6 * anchors[:, None] + torch.arange(6, device=device)).flatten()
    relative = center - anchor_centers

    def component_norm(offsets):
        return offsets.new_zeros(count).index_add_(0, labels, offsets.square().sum(1)).sqrt()

    initial_norm = component_norm(relative)

    @torch.no_grad()
    def fix_gauge(state):
        state[fixed] = initial[fixed]
        offsets = state[:-3].view(-1, 6)[:, 3:] - anchor_centers
        norms = component_norm(offsets)
        factor = torch.where(norms > 1e-8, initial_norm / norms.clamp_min(1e-8), 1)
        state[:-3].view(-1, 6)[:, 3:] = anchor_centers + offsets * factor[labels, None]
        return state

    def cameras(state):
        states = state[:-3].view(-1, 6)
        rotation = roma.rotvec_to_rotmat(states[:, :3])
        current_center = states[:, 3:] * scale + origin
        translation = -(rotation @ current_center[..., None])
        out = torch.cat((rotation, translation), dim=2)
        focal = state[-3].exp().clamp(0.25 * math.hypot(*size), 10 * math.hypot(*size))
        K = torch.eye(3, device=device).expand(n, -1, -1).clone()
        K[:, 0, 0] = K[:, 1, 1] = focal
        K[:, :2, 2] = state[-2:] * state.new_tensor(size)
        return out.detach().cpu().numpy(), K.detach().cpu().numpy()

    return initial, fixed, fix_gauge, cameras, int(count)


def batches(verified, device, edges_per_batch=128, *, split_points=True):
    # Put similar match counts together to limit padding without dropping observations.
    keys = sorted(verified, key=lambda pair: len(verified[pair][0]))
    for group in range(0, len(keys), edges_per_batch):
        edges = keys[group:group + edges_per_batch]
        values = [verified[key] for key in edges]
        width = max(len(value[0]) for value in values)
        train = np.zeros((len(edges), width), dtype=bool)
        check = train.copy()
        points = np.zeros((2, len(edges), width, 3), dtype=np.float32)
        for i, (a, b, _) in enumerate(values):
            points[:, i, :len(a)] = a, b
            if split_points:
                check[i, 4:len(a):5] = True
            train[i, :len(a)] = ~check[i, :len(a)]
        indices = torch.as_tensor(edges, device=device)
        pixel_scale = torch.as_tensor([v[2] for v in values], device=device, dtype=torch.float32)
        a, b = torch.as_tensor(points, device=device)
        yield indices, a, b, pixel_scale[:, None], torch.as_tensor(train, device=device), torch.as_tensor(check, device=device)


def solve_alignment(verified, extrinsic, intrinsic, confidence, size, device, initial_error, use_lm,
                    *, calibration="joint", translation_only=False, split_points=True, center_prior=0.0):
    if not verified:
        return extrinsic, intrinsic, {"components": len(extrinsic), "iterations": 0, "fallback": "no_verified_pairs"}
    data = list(batches(verified, device, edges_per_batch=128 if use_lm else 1024,
                        split_points=split_points))
    initial, fixed, fix_gauge, cameras, count = preparation(extrinsic, intrinsic, confidence, size, list(verified), device)
    dims = initial.numel()
    idx = torch.arange(6, device=device)
    if calibration in ("fixed_shared", "fixed_per_frame"):
        fixed = torch.cat((fixed, torch.arange(dims - 3, dims, device=device)))
    elif calibration == "focal":
        fixed = torch.cat((fixed, torch.arange(dims - 2, dims, device=device)))
    elif calibration != "joint":
        raise ValueError(f"Unknown GA calibration mode: {calibration}")
    if translation_only:
        rotations = (6 * torch.arange(len(extrinsic), device=device)[:, None] + idx[:3]).flatten()
        fixed = torch.cat((fixed, rotations)).unique()
    centers = initial[:-3].view(-1, 6)[:, 3:]
    span = torch.linalg.vector_norm(centers - centers[:1], dim=1).max().clamp_min(1e-8)
    center_ids = (6 * torch.arange(len(extrinsic), device=device)[:, None] + idx[3:]).flatten()
    prior_weight = (center_prior / span).square()
    inverse = torch.linalg.inv(torch.as_tensor(intrinsic, device=device)) if calibration == "fixed_per_frame" else None
    for index, (pairs, *rest) in enumerate(data):
        edge_idx = (6 * pairs[..., None] + idx).flatten(1)
        params = torch.cat((edge_idx, torch.arange(dims - 3, dims, device=device).expand(len(pairs), -1)), dim=1)
        edge_intrinsics = tuple(inverse[ids] for ids in pairs.unbind(1)) if inverse is not None else None
        data[index] = (params, edge_intrinsics, *rest)

    def objective(state, linearize=False, holdout=False):
        total = state.new_zeros(())
        use_prior = center_prior > 0 and not holdout
        if use_prior:
            difference = state[center_ids] - initial[center_ids]
            total = prior_weight * difference.square().sum() / 2
        if linearize:
            hessian = state.new_zeros(dims * dims)
            gradient = torch.zeros_like(state)
            if use_prior:
                hessian[center_ids * (dims + 1)] = prior_weight
                gradient[center_ids] = prior_weight * difference
        for indices, edge_intrinsics, a, b, sigma, train, test in data:
            mask = test if holdout else train
            local = state[indices]
            matrix = fundamental(local, size, edge_intrinsics)
            if linearize:
                residual, df = epipolar(matrix, a, b, derivative=True)
            else:
                residual = epipolar(matrix, a, b)
            u = residual / sigma
            total = total + torch.where(mask, torch.sqrt(1 + u.square()) - 1, 0).sum()
            if linearize:
                # Finite differences are evaluated per edge on the nine F entries,
                # before applying the analytical derivative for each match.
                eps = 1e-3
                offset = torch.eye(local.shape[1], device=device) * eps
                expanded = tuple(inv[:, None] for inv in edge_intrinsics) if edge_intrinsics is not None else None
                df_dparams = (fundamental(local[:, None] + offset, size, expanded)
                              - fundamental(local[:, None] - offset, size, expanded)) / (2 * eps)
                jac = (df @ df_dparams.flatten(-2).transpose(1, 2)) / sigma[..., None]
                weighted = jac * torch.where(mask, torch.rsqrt(1 + u.square()), 0)[..., None]
                edge_h = jac.transpose(1, 2) @ weighted
                edge_g = weighted.transpose(1, 2) @ u[..., None]
                gradient.index_add_(0, indices.flatten(), edge_g.flatten())
                flat_indices = indices[:, :, None] * dims + indices[:, None, :]
                hessian.index_add_(0, flat_indices.flatten(), edge_h.flatten())
            elif state.requires_grad:
                # Release this batch's activation memory before the next one.
                total.backward()
                total = total.detach()
        if linearize:
            return total, hessian.view(dims, dims), gradient
        return total

    before = float(objective(initial, holdout=split_points))
    iterations = 0
    state = initial.clone()
    if use_lm:
        with torch.no_grad():
            damping = 1e-3
            value, hessian, gradient = objective(state, linearize=True)
            for iteration in range(40):
                iterations = iteration + 1
                diagonal = hessian.diagonal().clamp_min(1e-5)
                system = hessian + torch.diag(damping * diagonal)
                system[fixed, :] = 0
                system[:, fixed] = 0
                system[fixed, fixed] = 1
                gradient[fixed] = 0
                factor, status = torch.linalg.cholesky_ex(system)
                if int(status) != 0:
                    damping *= 4
                    continue
                step = torch.cholesky_solve(-gradient[:, None], factor).flatten()
                candidate = fix_gauge(state + step)
                updated = objective(candidate)
                predicted = -step @ (gradient + (hessian @ step) / 2)
                ratio = float((value - updated) / predicted) if predicted > 0 else -1
                if math.isfinite(ratio) and ratio > 1e-4:
                    state = candidate
                    if float(value - updated) <= 1e-5 * max(float(value), 1):
                        break
                    damping = max(damping / 3, 1e-8) if ratio > 0.75 else damping
                    value, hessian, gradient = objective(state, linearize=True)
                else:
                    damping *= 4
                    if damping > 1e8:
                        break
    else:
        state.requires_grad_()
        lr, end = get_default_lr(initial_error)
        optimizer = torch.optim.Adam((state,), lr=lr)
        for iteration in range(300):
            iterations = iteration + 1
            optimizer.param_groups[0]["lr"] = cosine_schedule(iteration / 300, lr, end)
            optimizer.zero_grad()
            objective(state)
            state.grad[fixed] = 0
            optimizer.step()
            fix_gauge(state)
        state = state.detach()

    after = float(objective(state, holdout=split_points))
    if not math.isfinite(after):
        return extrinsic, intrinsic, {"components": count, "iterations": iterations, "fallback": "nonfinite_solution"}
    pose, intr = cameras(state)
    if inverse is not None:
        intr = intrinsic
    residual_split = "holdout" if split_points else "train"
    return pose, intr, {
        "components": count,
        "iterations": iterations,
        f"{residual_split}_before": before,
        f"{residual_split}_after": after,
        "shared_focal_ratio": float(intr[0, 0, 0] / initial[-3].exp().clamp(
            0.25 * math.hypot(*size), 10 * math.hypot(*size),
        ).cpu()),
        "principal_point_motion_px": float(((state[-2:] - initial[-2:]) * state.new_tensor(size)).norm()),
    }


def compare_alignment(images, extrinsic, intrinsic, depth, confidence, *, graph_budget):
    width, height = images.shape[-1], images.shape[-2]
    device = images.device
    if len(images) < 2:
        raise ValueError("GA needs at least two images")
    if graph_budget < 1:
        raise ValueError("The per-frame matching budget must be positive")
    start = time.perf_counter()
    graph = overlap_pairs(extrinsic, intrinsic, depth, device, graph_budget)
    graph_seconds = time.perf_counter() - start
    neighbors, _ = image_pair_candidates(extrinsic, 30, unique_pairs=True)
    original = [(i, j) for i, row in neighbors.items() for j in row]
    xfeat = torch.hub.load("verlab/accelerated_features", "XFeat", pretrained=True, top_k=4096)
    cv2.setNumThreads(1)

    def match(edges):
        if not edges:
            return {}
        matched = match_image_pairs(xfeat, images, *map(list, zip(*edges)), 16)
        with ThreadPoolExecutor(max_workers=8) as workers:
            pairs = workers.map(lambda xy: verify_pair(xy, width, height), matched)
            return {edge: data for edge, data in zip(edges, pairs) if data is not None}

    start = time.perf_counter()
    verified = match(original)
    seconds = time.perf_counter() - start
    rows = {}
    initial_error = original_median(verified, extrinsic, intrinsic, device)
    for name, lm in (("robust_adam", False), ("robust_lm", True)):
        start = time.perf_counter()
        pose, intr, info = solve_alignment(verified, extrinsic, intrinsic, confidence, (width, height), device, initial_error, lm)
        rows[name] = (pose, intr, dict(info, matching_s=seconds, optimization_s=time.perf_counter() - start,
                                    candidate_pairs=len(original), verified_pairs=len(verified)))
    start = time.perf_counter()
    extra = match(sorted(set(graph) - set(original)))
    new_seconds = time.perf_counter() - start
    checked = {edge: data for edge in graph if (data := verified.get(edge, extra.get(edge))) is not None}
    start = time.perf_counter()
    pose, intr, info = solve_alignment(checked, extrinsic, intrinsic, confidence, (width, height), device, initial_error, True)
    rows["overlap_lm"] = (pose, intr, dict(info, graph_s=graph_seconds, added_matching_s=new_seconds,
                                         optimization_s=time.perf_counter() - start, candidate_pairs=len(graph),
                                         verified_pairs=len(checked), budget=graph_budget))
    return rows


@torch.no_grad()
def original_median(verified, extrinsic, intrinsic, device):
    # On the verified observations, retain the original three-branch Adam rule.
    if not verified:
        return 0.0
    r = torch.as_tensor(extrinsic[:, :3, :3], device=device)
    t = torch.as_tensor(extrinsic[:, :3, 3], device=device)
    inverse = torch.linalg.inv(torch.as_tensor(intrinsic, device=device))
    residuals = []
    for ij, a, b, _, train, test in batches(verified, device):
        i, j = ij.unbind(1)
        rel = r[j] @ r[i].transpose(1, 2)
        translate = t[j] - (rel @ t[i, :, None])[..., 0]
        matrix = inverse[j].transpose(1, 2) @ skew(translate) @ rel @ inverse[i]
        norm = torch.linalg.vector_norm(translate, dim=1)[:, None, None].clamp_min(1e-8)
        residuals.append(epipolar(matrix / norm, a, b)[train | test].abs().cpu())
    return float(torch.cat(residuals).median())
