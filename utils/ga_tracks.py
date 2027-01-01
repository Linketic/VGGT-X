"""Translation refinement from shared 3D tracks with fixed rotation and calibration."""

import cv2
import numpy as np
from scipy.sparse import bsr_matrix, coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve


def collect_klt_tracks(images, *, max_features=280, max_views=10):
    """Build short, geometrically verified tracks from an RGB image tensor."""
    frames = (images.detach().float().cpu().permute(0, 2, 3, 1).numpy() * 255).round()
    frames = frames.clip(0, 255).astype(np.uint8)
    gray = [cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY) for frame in frames]
    tracks = []
    active = np.empty(0, dtype=int)
    cv2.setNumThreads(2)
    for index, (previous, current) in enumerate(zip(gray, gray[1:]), 1):
        existing = np.asarray([tracks[item][-1][1] for item in active], np.float32).reshape(-1, 2)
        mask = np.full(previous.shape, 255, np.uint8)
        for xy in existing:
            cv2.circle(mask, tuple(np.rint(xy).astype(int)), 8, 0, -1)
        new = cv2.goodFeaturesToTrack(previous, max_features, 0.007, 8, mask=mask)
        if new is not None:
            created = np.arange(len(tracks), len(tracks) + len(new))
            active = np.r_[active, created]
            existing = np.r_[existing, new[:, 0]]
            tracks.extend([(index - 1, xy)] for xy in new[:, 0])
        if len(active) < 8:
            active = np.empty(0, dtype=int)
            continue
        next_xy, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, existing, None, winSize=(21, 21), maxLevel=3)
        backward, reverse, _ = cv2.calcOpticalFlowPyrLK(current, previous, next_xy, None, winSize=(21, 21), maxLevel=3)
        valid = status.ravel().astype(bool) & reverse.ravel().astype(bool)
        valid &= np.linalg.norm(backward - existing, axis=1) < 0.7
        valid &= ((next_xy >= 1) & (next_xy < np.array([current.shape[1], current.shape[0]]) - 1)).all(axis=1)
        selected = np.flatnonzero(valid)
        if len(selected) >= 8:
            try:
                _, inlier = cv2.findFundamentalMat(existing[selected], next_xy[selected], cv2.USAC_MAGSAC, 1., .999, 2000)
            except cv2.error:
                _, inlier = cv2.findFundamentalMat(existing[selected], next_xy[selected], cv2.FM_RANSAC, 1., .999, 2000)
            selected = selected[inlier.ravel().astype(bool)] if inlier is not None else selected[:0]
        else:
            selected = selected[:0]
        active = active[selected]
        for item, xy in zip(active, next_xy[selected]):
            tracks[item].append((index, xy))
        active = np.asarray([item for item in active if len(tracks[item]) < max_views], dtype=int)
    return [track for track in tracks if len(track) >= 3]


def ga_track_refinement(images, poses, intrinsic, *, prior=8000.0, prior_poses=None,
                        max_features=280, max_views=10, iterations=8, diagnostics=None):
    """Apply the fixed-calibration track translation update after global alignment."""
    tracks = collect_klt_tracks(images, max_features=max_features, max_views=max_views)
    if not tracks:
        if diagnostics is not None:
            diagnostics.update(tracks=0, observations=0, accepted=False)
        return poses
    frame, point, pixels = zip(*(
        (frame, identifier, xy) for identifier, track in enumerate(tracks) for frame, xy in track
    ))
    updated = refine_track_centers(
        poses, intrinsic, np.asarray(frame), np.asarray(point), np.asarray(pixels),
        prior=prior, prior_poses=prior_poses, iterations=iterations,
    )
    if diagnostics is not None:
        diagnostics.update(tracks=len(tracks), observations=len(frame), accepted=bool(np.any(updated != poses)))
    return updated


def _solve_track_step(system, rhs, camera_dims, *, sparse_cameras=False):
    # Each point has its own 3x3 block. Eliminate points before solving for cameras.
    point_system = system[camera_dims:, camera_dims:].tobsr(blocksize=(3, 3))
    cross = system[:camera_dims, camera_dims:]
    try:
        point_inverse = bsr_matrix((np.linalg.inv(point_system.data), point_system.indices,
                                    point_system.indptr), shape=point_system.shape)
        reduce = cross @ point_inverse
        camera_system = system[:camera_dims, :camera_dims] - reduce @ cross.T
        point_rhs = rhs[camera_dims:]
        camera_rhs = rhs[:camera_dims] - reduce @ point_rhs
        cameras = (spsolve(camera_system.tocsc(), camera_rhs, permc_spec="MMD_AT_PLUS_A")
                   if sparse_cameras else np.linalg.solve(camera_system.toarray(), camera_rhs))
        points = point_inverse @ (point_rhs - cross.T @ cameras)
        return np.concatenate((cameras, points))
    except np.linalg.LinAlgError:
        return spsolve(system, rhs, permc_spec="MMD_AT_PLUS_A")


def refine_track_centers(poses, intrinsic, frame, point, pixels, *, prior=0.0,
                         prior_poses=None, iterations=8, reprojection=True):
    """Fit camera centers and track points by iteratively weighting reprojection.

    Track IDs must be contiguous and each track must span at least three views.
    The caller supplies geometrically filtered tracks. If given, prior_poses
    supplies W2C predictions in the same coordinate system as poses.
    With reprojection disabled, solve only the camera-center prior in the same gauge.
    """
    if not reprojection and prior <= 0:
        raise ValueError("Disabling reprojection requires a positive camera-center prior")
    if len(frame) == 0:
        return poses.copy()
    num_cameras = len(poses)
    num_points = int(point.max()) + 1
    graph = coo_matrix((np.ones(len(frame)), (frame, num_cameras + point)),
                       shape=(num_cameras + num_points,) * 2)
    if connected_components(graph, directed=False, return_labels=False) != 1:
        return poses.copy()
    rotation = poses[:, :3, :3].astype(np.float64)
    initial = -(rotation.transpose(0, 2, 1) @ poses[:, :3, 3:])[..., 0]
    origin = initial[0]
    span = np.linalg.norm(initial - origin, axis=1)
    scale = span.max()
    if scale < 1e-8:
        return poses.copy()
    centers = (initial - origin) / scale
    anchor = int(span.argmax())
    axis = int(abs(centers[anchor]).argmax())
    camera_dims = 3 * len(centers)
    dims = camera_dims + 3 * num_points
    fixed = np.array([0, 1, 2, 3 * anchor + axis])
    reference = centers
    if prior_poses is not None:
        raw = -(prior_poses[:, :3, :3].astype(np.float64).transpose(0, 2, 1) @ prior_poses[:, :3, 3:])[..., 0]
        # Match the fixed origin and baseline coordinate before applying the prior.
        raw = raw - raw[0]
        baseline = raw[anchor, axis]
        if baseline * centers[anchor, axis] > 0 and abs(baseline) > scale * 1e-3:
            reference = raw * (centers[anchor, axis] / baseline)
        else:
            reference = raw / scale
    if not reprojection:
        optimum = reference.copy()
        optimum.flat[fixed] = centers.flat[fixed]
        result = poses.copy()
        result[:, :3, 3] = -(rotation @ (optimum * scale + origin)[..., None])[..., 0]
        return result

    # A pixel observation contributes two linear equations in X - C.
    # Dividing their residuals by depth gives the pixel reprojection error.
    projection = intrinsic[frame] @ rotation[frame]
    axes = projection[:, :2] - pixels[:, :, None] * projection[:, 2:3]
    columns = np.concatenate((3 * frame[:, None], camera_dims + 3 * point[:, None]), axis=1)
    columns = (columns[..., None] + np.arange(3)).reshape(-1, 6)
    rows = np.broadcast_to(np.arange(2 * len(frame)).reshape(-1, 2, 1), (len(frame), 2, 6))
    matrix = coo_matrix((np.concatenate((-axes, axes), axis=2).ravel(),
                         (rows.ravel(), np.broadcast_to(columns[:, None], rows.shape).ravel())),
                        shape=(2 * len(frame), dims)).tocsr()
    free = np.setdiff1d(np.arange(dims), fixed)
    rhs = -(matrix[:, fixed] @ centers.ravel()[fixed])
    matrix = matrix[:, free]
    camera_prior = np.where(free < camera_dims, prior ** 2, 0.0)
    prior_target = np.zeros(len(free))
    prior_target[free < camera_dims] = reference.ravel()[free[free < camera_dims]]
    weights = np.ones(len(frame))
    state = np.zeros(dims)
    state[fixed] = centers.ravel()[fixed]
    for _ in range(iterations):
        weighted = matrix.multiply(np.repeat(weights, 2)[:, None]).tocsr()
        system = (weighted.T @ weighted).tocsc() + diags(camera_prior)
        # Damping protects against points with almost parallel rays.
        system += diags(system.diagonal().clip(min=1.0) * 1e-10)
        target = weighted.T @ (np.repeat(weights, 2) * rhs) + camera_prior * prior_target
        state[free] = _solve_track_step(system, target, camera_dims - len(fixed))
        if not np.isfinite(state).all():
            return poses.copy()
        offset = state[camera_dims:].reshape(-1, 3)[point] - state[:camera_dims].reshape(-1, 3)[frame]
        depth = np.einsum("ni,ni->n", rotation[frame, 2], offset)
        distance = abs(depth).clip(min=0.02)
        pixel_error = np.linalg.norm(np.einsum("nij,nj->ni", axes, offset), axis=1) / distance
        weights = np.sqrt(1 / np.maximum(1, pixel_error / 2)) / distance
    # For a valid scene solution most rays must point in front of their cameras.
    if np.mean(depth > 0) < 0.8:
        return poses.copy()
    optimized = state[:camera_dims].reshape(-1, 3) * scale + origin
    result = poses.copy()
    result[:, :3, 3] = -(rotation @ optimized[..., None])[..., 0]
    return result
