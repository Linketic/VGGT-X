"""Conservative relative-rotation averaging around a feed-forward pose estimate."""

from collections import defaultdict

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation


def _bearing_rotation(a, b, tolerance):
    # Test the rotation-only explanation before decomposing an essential matrix.
    keep = np.ones(len(a), dtype=bool)
    for _ in range(3):
        u, _, vh = np.linalg.svd(b[keep].T @ a[keep])
        u[:, -1] *= np.linalg.det(u @ vh)
        rotation = u @ vh
        keep = np.linalg.norm(a @ rotation.T - b, axis=1) < tolerance
        if keep.sum() < max(24, 0.8 * len(a)):
            return None
    return rotation, float(keep.mean())


def _estimate_edge(matches, intrinsics):
    normal = []
    focal = np.mean(intrinsics[:, (0, 1), (0, 1)])
    for pix, k in zip(matches.transpose(1, 0, 2), intrinsics):
        rays = np.pad(pix, ((0, 0), (0, 1)), constant_values=1) @ np.linalg.inv(k).T
        normal.append(np.ascontiguousarray(rays[:, :2] / rays[:, 2:]))
    a, b = normal
    if any((np.diff(np.percentile(x, (10, 90), axis=0), axis=0) * focal < 24).any() for x in normal):
        return None
    rays = [np.pad(x, ((0, 0), (0, 1)), constant_values=1) for x in normal]
    a_ray, b_ray = [x / np.linalg.norm(x, axis=1, keepdims=True) for x in rays]
    pure = _bearing_rotation(a_ray, b_ray, 1.5 / focal)
    if pure is not None:
        rotation, fraction = pure
        return rotation, fraction, "bearing"

    try:
        essential, mask = cv2.findEssentialMat(a, b, np.eye(3), cv2.USAC_MAGSAC, 0.999,
                                               1.25 / focal, maxIters=1000)
    except cv2.error as error:
        if "!model.empty()" not in str(error):
            raise
        return None
    if essential is None or mask is None or essential.shape != (3, 3):
        return None
    count = int(np.count_nonzero(mask))
    if count < max(24, 0.5 * len(a)):
        return None
    front, rotation, _, valid, _ = cv2.recoverPose(essential, a, b, np.eye(3), distanceThresh=100.0,
                                                  mask=mask.copy())
    if front < max(24, 0.65 * count):
        return None
    keep = valid.ravel().astype(bool)
    parallax = np.median(np.linalg.norm(a_ray[keep] @ rotation.T - b_ray[keep], axis=1))
    if parallax < np.deg2rad(0.6):
        return None
    return rotation, float(front / len(a)), "essential"


def estimate_rotation_edges(pose, intrinsic, tracks):
    candidates = defaultdict(list)
    for track in tracks:
        for k, (i, x) in enumerate(track):
            for j, y in track[k + 1:]:
                candidates[i, j].append((x, y))
    supported = {edge: matches for edge, matches in candidates.items() if len(matches) >= 24}
    neighbors = defaultdict(list)
    for (i, j), matches in supported.items():
        neighbors[i].append((i, j))
        neighbors[j].append((i, j))
    selected = {edge for row in neighbors.values()
                for edge in sorted(row, key=lambda edge: (-len(supported[edge]), edge))[:6]}
    rotations = pose[:, :3, :3]
    edges = {}
    for i, j in sorted(selected):
        points = np.asarray(supported[i, j], dtype=np.float64)
        if len(points) > 768:
            points = points[np.linspace(0, len(points) - 1, 768, dtype=int)]
        result = _estimate_edge(points, intrinsic[[i, j]])
        if result is None:
            continue
        rotation, fraction, model = result
        predicted = rotations[j] @ rotations[i].T
        disagreement = Rotation.from_matrix(rotation @ predicted.T).magnitude()
        if disagreement <= np.deg2rad(12):
            edges[i, j] = (rotation, np.sqrt(min(len(points) * fraction, 160) / 160) * fraction, model)
    return edges


def refine_rotations(pose, edges, prior=1.0):
    if not edges:
        return pose.copy()
    i, j = np.asarray(list(edges)).T
    measured = np.stack([row[0] for row in edges.values()])
    weights = np.asarray([row[1] for row in edges.values()])
    rotations = pose[:, :3, :3]
    degree = np.bincount(np.r_[i, j], weights=np.tile(weights, 2), minlength=len(pose))
    root_weight = np.sqrt(weights)
    root_prior = np.sqrt(prior * degree)
    scale = np.deg2rad(2.0)
    limit = np.deg2rad(3.0)
    sparse = lil_matrix((3 * (len(edges) + len(pose)), 3 * len(pose)), dtype=bool)
    for row, (a, b) in enumerate(zip(i, j)):
        sparse[3 * row:3 * row + 3, 3 * a:3 * a + 3] = True
        sparse[3 * row:3 * row + 3, 3 * b:3 * b + 3] = True
    offset = 3 * len(edges)
    ids = np.arange(3 * len(pose))
    sparse[offset + ids, ids] = True

    def residual(delta):
        delta = delta.reshape(-1, 3)
        current = Rotation.from_rotvec(delta).as_matrix() @ rotations
        relative = current[j] @ current[i].transpose(0, 2, 1)
        error = Rotation.from_matrix(measured.transpose(0, 2, 1) @ relative).as_rotvec()
        norm = np.linalg.norm(error, axis=1)
        # Exact pseudo-Huber objective on the geodesic angle of each edge.
        robust = np.sqrt(2 / (np.hypot(norm / scale, 1) + 1))
        return np.r_[(error * (root_weight * robust)[:, None]).ravel(), (delta * root_prior[:, None]).ravel()]

    initial = np.zeros(3 * len(pose))
    solution = least_squares(residual, initial, jac_sparsity=sparse.tocsr(), bounds=(-limit, limit),
                             max_nfev=24, ftol=1e-5)
    if not np.isfinite(solution.x).all() or np.linalg.norm(solution.fun) >= np.linalg.norm(residual(initial)):
        return pose.copy()
    result = pose.copy()
    result[:, :3, :3] = Rotation.from_rotvec(solution.x.reshape(-1, 3)).as_matrix() @ rotations
    centers = -np.linalg.solve(rotations, pose[:, :3, 3:])
    result[:, :3, 3:] = -result[:, :3, :3] @ centers
    return result
