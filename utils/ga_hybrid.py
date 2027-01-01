"""Fixed-rotation GA with separately normalized pair and multi-view track terms."""

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

from utils.ga_tracks import _solve_track_step

PIXEL_NOISE = 2.0
MIN_DEPTH = 0.002
HUBER = 2.0


def _huber(norm):
    return np.where(norm <= HUBER, 0.5 * norm ** 2, HUBER * (norm - 0.5 * HUBER))


class _Pairs:
    def __init__(self, maps, frames, pixels):
        order = np.lexsort((frames[:, 1], frames[:, 0]))
        frames, pixels = frames[order], pixels[order]
        self.edges, self.edge_ids, counts = np.unique(frames, axis=0, return_inverse=True, return_counts=True)
        self.first, self.second = self.edges.T
        self.starts = np.r_[0, counts.cumsum()[:-1]]
        basis = np.cross(np.eye(3)[:, None], np.eye(3)[None]).transpose(0, 2, 1)
        inv = np.linalg.inv(maps)
        matrix = inv[self.second].transpose(0, 2, 1)[:, None] @ basis @ inv[self.first][:, None]
        a, b = np.pad(pixels.astype(np.float64), ((0, 0), (0, 0), (0, 1)),
                      constant_values=1).transpose(1, 0, 2)
        selected = matrix[self.edge_ids]
        forward = np.einsum("nijk,nk->nij", selected, a)
        self.numerator = np.einsum("nij,nj->ni", forward, b)
        self.forward = np.ascontiguousarray(forward[..., :2])
        self.reverse = np.einsum("nijk,nj->nik", selected, b)[..., :2]
        ids = 3 * self.edges[..., None] + np.arange(3)
        self.columns = np.concatenate((ids[:, 0], ids[:, 1]), axis=1)

    def residual(self, centers, linearize):
        difference = (centers[self.first] - centers[self.second])[self.edge_ids]
        a = np.einsum("nij,ni->nj", self.forward, difference)
        b = np.einsum("nij,ni->nj", self.reverse, difference)
        den_a = np.sum(a * a, axis=1).clip(min=1e-14)
        den_b = np.sum(b * b, axis=1).clip(min=1e-14)
        num = np.einsum("ni,ni->n", self.numerator, difference)
        root = np.sqrt(1 / den_a + 1 / den_b)
        error = num * root / PIXEL_NOISE
        if not linearize:
            return error
        grad_a = np.einsum("nij,nj->ni", self.forward, a) / den_a[:, None] ** 2
        grad_b = np.einsum("nij,nj->ni", self.reverse, b) / den_b[:, None] ** 2
        grad_a[den_a <= 1e-14] = 0
        grad_b[den_b <= 1e-14] = 0
        jac = (root[:, None] * self.numerator - (num / root)[:, None] * (grad_a + grad_b)) / PIXEL_NOISE
        return error, jac


class _Tracks:
    def __init__(self, maps, centers, frames, points, pixels):
        self.count = 0
        if not len(frames):
            return
        rays = (np.linalg.inv(maps)[frames] @ np.c_[pixels, np.ones(len(frames))][..., None])[..., 0]
        rays /= np.linalg.norm(rays, axis=1, keepdims=True)
        projectors = np.eye(3) - rays[..., None] * rays[:, None, :]
        lhs = np.zeros((int(points.max()) + 1, 3, 3))
        rhs = np.zeros((len(lhs), 3))
        np.add.at(lhs, points, projectors)
        np.add.at(rhs, points, (projectors @ centers[frames, :, None])[..., 0])
        conditioned = np.linalg.eigvalsh(lhs)[:, 0] > 1e-7
        positions = np.linalg.solve(lhs + 1e-9 * np.eye(3), rhs[..., None])[..., 0]
        depth = np.einsum("ni,ni->n", maps[frames, 2], positions[points] - centers[frames])
        bad_tracks = np.bincount(points[depth <= MIN_DEPTH], minlength=len(lhs)) > 0
        selected = conditioned & ~bad_tracks
        keep = selected[points]
        self.initial = positions[selected]
        self.count = len(self.initial)
        self.frames, self.points = frames[keep], np.cumsum(selected)[points[keep]] - 1
        self.maps, self.pixels = maps[self.frames], pixels[keep]
        camera = 3 * self.frames[:, None] + np.arange(3)
        point = 3 * (len(centers) + self.points[:, None]) + np.arange(3)
        columns = np.concatenate((camera, point), axis=1)
        self.columns = np.broadcast_to(columns[:, None], (len(self.frames), 2, 6)).ravel()
        self.rows = np.repeat(np.arange(2 * len(self.frames)), 6)

    def residual(self, centers, points, linearize):
        projected = (self.maps @ (points[self.points] - centers[self.frames])[..., None])[..., 0]
        depth = projected[:, 2]
        if np.any(depth <= MIN_DEPTH):
            return None
        pixel = projected[:, :2] / depth[:, None]
        error = (pixel - self.pixels) / PIXEL_NOISE
        if not linearize:
            return error
        jac = (self.maps[:, :2] - pixel[..., None] * self.maps[:, 2:]) / (depth[:, None, None] * PIXEL_NOISE)
        return error, jac


class HybridTranslation:
    """Prepare one observation pool and independently fit a fixed pair fraction and prior."""

    def __init__(self, pose, intrinsic, frame, point, pixels, pair_frames, pair_pixels, pair_only):
        self.pose = pose.astype(np.float64)
        self.rotation = self.pose[:, :3, :3]
        self.camera_count = len(pose)
        centers = -np.linalg.solve(self.rotation, self.pose[:, :3, 3:])[..., 0]
        self.origin = centers[0].copy()
        centers -= self.origin
        length = np.linalg.norm(centers, axis=1)
        anchor = int(length.argmax())
        self.scale = length[anchor]
        if self.scale < 1e-8:
            self.scale = 0.0
            return
        self.centers = centers / self.scale
        axis = int(abs(self.centers[anchor]).argmax())
        self.fixed = (0, 1, 2, 3 * anchor + axis)
        maps = intrinsic.astype(np.float64) @ self.rotation
        self.tracks = _Tracks(maps, self.centers, frame, point, pixels)
        self.pairs = _Pairs(maps, pair_frames, pair_pixels) if len(pair_frames) else None
        self.only = _Pairs(maps, pair_frames[pair_only], pair_pixels[pair_only]) if pair_only.any() else None

    def fit(self, pair_fraction, prior, *, iterations=8):
        if not self.scale:
            return self.pose.copy(), dict(steps=0, track_observations=0, pair_observations=0)
        track = self.tracks if self.tracks.count and pair_fraction < 1 else None
        pair = (self.pairs if pair_fraction == 1 else self.only) if pair_fraction > 0 else None
        sizes = dict(track_observations=len(track.frames) if track else 0,
                     pair_observations=len(pair.numerator) if pair else 0)
        if track is None and pair is None:
            return self.pose.copy(), dict(steps=0, **sizes)
        track_weight = (1 - pair_fraction if pair else 1) / len(track.frames) if track else 0
        pair_weight = (pair_fraction if track else 1) / len(pair.numerator) if pair else 0
        cams = 3 * self.camera_count
        initial = np.r_[self.centers.ravel(), track.initial.ravel()] if track else self.centers.ravel().copy()
        state = initial.copy()
        free = np.setdiff1d(np.arange(len(state)), self.fixed)
        prior_weight = prior / self.camera_count

        def objective(vector, linearize=False):
            centers = vector[:cams].reshape(-1, 3)
            shift = vector[:cams] - initial[:cams]
            loss = 0.5 * prior_weight * (shift @ shift)
            if linearize:
                diagonal = np.r_[np.full(cams, prior_weight), np.zeros(len(vector) - cams)]
                system = diags(diagonal, format="csr")
                gradient = np.r_[prior_weight * shift, np.zeros(len(vector) - cams)]
            if track:
                value = track.residual(centers, vector[cams:].reshape(-1, 3), linearize)
                if value is None:
                    return np.inf
                error = value[0] if linearize else value
                norm = np.linalg.norm(error, axis=1)
                loss += track_weight * _huber(norm).sum()
                if linearize:
                    weight = np.sqrt(track_weight / np.maximum(1, norm / HUBER))[:, None]
                    jac = value[1] * weight[..., None]
                    block = np.concatenate((-jac, jac), axis=2).ravel()
                    matrix = coo_matrix((block, (track.rows, track.columns)),
                                        shape=(len(track.rows) // 6, len(vector))).tocsr()
                    system += matrix.T @ matrix
                    gradient += matrix.T @ (error * weight).ravel()
            if pair:
                value = pair.residual(centers, linearize)
                error = value[0] if linearize else value
                norm = abs(error)
                loss += pair_weight * _huber(norm).sum()
                if linearize:
                    jac = value[1]
                    irls = pair_weight / np.maximum(1, norm / HUBER)
                    local_g = np.add.reduceat(jac * (irls * error)[:, None], pair.starts, axis=0)
                    local_h = np.add.reduceat(jac[:, :, None] * jac[:, None, :] * irls[:, None, None],
                                              pair.starts, axis=0)
                    block = np.concatenate((local_h, -local_h), axis=2)
                    block = np.concatenate((block, -block), axis=1)
                    rows, cols = np.broadcast_arrays(pair.columns[:, :, None], pair.columns[:, None, :])
                    system += coo_matrix((block.ravel(), (rows.ravel(), cols.ravel())),
                                         shape=(len(vector), len(vector))).tocsr()
                    np.add.at(gradient, pair.columns.ravel(), np.c_[local_g, -local_g].ravel())
            return (loss, system, gradient) if linearize else loss

        accepted = 0
        damping = 1e-3
        for _ in range(iterations):
            current, system, gradient = objective(state, linearize=True)
            reduced = system[free][:, free].tocsc()
            diagonal = reduced.diagonal().clip(min=1e-6)
            success = False
            for _ in range(5):
                system = reduced + diags(damping * diagonal)
                rhs = -gradient[free]
                step = (_solve_track_step(system, rhs, cams - len(self.fixed), sparse_cameras=True)
                        if track else spsolve(system, rhs, permc_spec="MMD_AT_PLUS_A"))
                candidate = state.copy()
                candidate[free] += step
                updated = objective(candidate)
                if np.isfinite(updated) and updated < current:
                    state = candidate
                    damping = max(1e-6, damping * 0.4)
                    accepted += 1
                    success = True
                    break
                damping *= 4
            if not success or current - updated < 1e-7 * max(1, current):
                break
        result = self.pose.copy()
        if accepted:
            centers = state[:cams].reshape(-1, 3) * self.scale + self.origin
            result[:, :3, 3:] = -self.rotation @ centers[..., None]
        return result, dict(steps=accepted, **sizes)
