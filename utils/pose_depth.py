"""Local pose and depth refinement with held-out multiview validation."""

from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


class _Scene:

    def __init__(self, images, depth, confidence, poses, intrinsic):
        self.device = images.device
        self.images = (
            (images.detach().cpu().permute(0, 2, 3, 1).numpy() * 255).round().clip(0, 255).astype(np.uint8)
        )
        self.depth, self.confidence = (depth, confidence)
        self.poses, self.K = (poses, intrinsic)
        self.count, self.h, self.w = depth.shape
        self.frames = [self._prepare(i) for i in range(self.count)]

    def rgb(self, i):
        return self.images[i]

    def frame(self, i):
        return self.frames[i]

    def _prepare(self, i):
        depth, confidence = (self.depth[i], self.confidence[i])
        finite = np.isfinite(depth) & (depth > 0) & np.isfinite(confidence)
        safe = np.where(finite, depth, 0)
        kernel = np.ones((3, 3), np.uint8)
        edge = cv2.dilate(safe, kernel) - cv2.erode(safe, kernel) > 0.05 * np.maximum(safe, 1e-08)
        median = cv2.medianBlur(safe, 3)
        valid = finite & ~(edge & (np.abs(safe - median) > 0.15 * np.maximum(median, 1e-08)))
        quality = np.zeros_like(depth)
        if finite.any():
            values = confidence[finite]
            valid &= confidence >= np.quantile(values, 0.02)
            _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
            ranks = (np.cumsum(counts) - 0.5 * (counts + 1)) / max(len(values) - 1, 1)
            quality[finite] = ranks[inverse] if len(values) > 1 else 0.5
        return dict(depth=safe, valid=valid, quality=quality, edge=edge)


def _tracks(source):
    cv2.setNumThreads(2)

    def detect(i):
        gray = cv2.cvtColor(source.rgb(i), cv2.COLOR_RGB2GRAY)
        kp, desc = cv2.SIFT_create(nfeatures=1400).detectAndCompute(gray, None)
        return (np.asarray([p.pt for p in kp], np.float32).reshape(-1, 2), desc)

    with ThreadPoolExecutor(8) as pool:
        features = list(pool.map(detect, range(source.count)))
    depth = []
    quality = []
    valid = []
    median = []
    for i in range(source.count):
        f = source.frame(i)
        depth.append(f["depth"])
        quality.append(f["quality"])
        valid.append(f["valid"])
        median.append(float(np.median(f["depth"][f["valid"]])) if f["valid"].any() else 1.0)
    pairs = set(
        ((i, i + off) for i in range(source.count) for off in [1, 2, 4, 8, 16, 32] if i + off < source.count)
    )
    eyes = source.poses[:, :3, 3]
    for i in range(source.count):
        candidates = np.flatnonzero(
            (np.abs(np.arange(source.count) - i) > 48)
            & (np.linalg.norm(eyes - eyes[i], axis=1) < median[i] * 1.5)
            & (source.poses[:, :3, 2] @ source.poses[i, :3, 2] > 0.5)
        )
        candidates = candidates[np.argsort(np.linalg.norm(eyes[candidates] - eyes[i], axis=1))[:2]]
        for j in candidates:
            pairs.add((min(i, int(j)), max(i, int(j))))
    pairs = sorted(pairs)

    def match(pair):
        a, b = pair
        pa, da = features[a]
        pb, db = features[b]
        if da is None or db is None or min(len(da), len(db)) < 30:
            return None
        matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=4), dict(checks=32))
        ab = matcher.knnMatch(da, db, k=2)
        ba = matcher.knnMatch(db, da, k=2)
        rev = {m.queryIdx: m.trainIdx for m, n in ba if m.distance < 0.72 * n.distance}
        m = [m for m, n in ab if m.distance < 0.72 * n.distance and rev.get(m.trainIdx) == m.queryIdx]
        if len(m) < 32:
            return None
        x = pa[[m.queryIdx for m in m]]
        y = pb[[m.trainIdx for m in m]]
        _, mask = cv2.findFundamentalMat(x, y, cv2.FM_RANSAC, 1.5, 0.999, 3000)
        if mask is None:
            return None
        keep = mask.ravel().astype(bool)
        x = x[keep]
        y = y[keep]
        if len(x) < 32:
            return None
        ix = np.rint(x).astype(int)
        iy = np.rint(y).astype(int)
        inside = (
            (ix[:, 0] >= 3)
            & (ix[:, 0] < source.w - 3)
            & (ix[:, 1] >= 3)
            & (ix[:, 1] < source.h - 3)
            & (iy[:, 0] >= 3)
            & (iy[:, 0] < source.w - 3)
            & (iy[:, 1] >= 3)
            & (iy[:, 1] < source.h - 3)
        )
        x = x[inside]
        y = y[inside]
        ix = ix[inside]
        iy = iy[inside]
        z1 = depth[a][ix[:, 1], ix[:, 0]]
        z2 = depth[b][iy[:, 1], iy[:, 0]]
        q1 = quality[a][ix[:, 1], ix[:, 0]].astype(np.float32)
        q2 = quality[b][iy[:, 1], iy[:, 0]].astype(np.float32)
        good = valid[a][ix[:, 1], ix[:, 0]] & valid[b][iy[:, 1], iy[:, 0]] & (q1 >= 0.1) & (q2 >= 0.1)
        x, y, z1, z2, q1, q2 = [v[good] for v in [x, y, z1, z2, q1, q2]]
        if len(x) < 24:
            return None
        ka, kb = (source.K[a], source.K[b])
        ra = np.c_[(x[:, 0] - ka[0, 2]) / ka[0, 0], (x[:, 1] - ka[1, 2]) / ka[1, 1], np.ones(len(x))].astype(
            np.float32
        )
        rb = np.c_[(y[:, 0] - kb[0, 2]) / kb[0, 0], (y[:, 1] - kb[1, 2]) / kb[1, 1], np.ones(len(y))].astype(
            np.float32
        )
        wa = ra * z1[:, None] @ source.poses[a, :3, :3].T + eyes[a]
        wb = rb * z2[:, None] @ source.poses[b, :3, :3].T + eyes[b]
        rel = np.linalg.norm(wa - wb, axis=1) / np.maximum((z1 + z2) * 0.5, 1e-08)
        if b - a > 48 and (len(x) < 50 or np.median(rel) > 0.12):
            return None
        order = np.random.default_rng(a * source.count + b + 17).permutation(len(x))[:160]
        x, y, z1, z2, q1, q2, ra, rb = [v[order] for v in [x, y, z1, z2, q1, q2, ra, rb]]
        return dict(
            a=np.full(len(x), a, np.int32),
            b=np.full(len(x), b, np.int32),
            uv_a=x,
            uv_b=y,
            d_a=z1,
            d_b=z2,
            ray_a=ra,
            ray_b=rb,
            weight=np.sqrt(q1 * q2).clip(0.1, 1),
            pair_weight=np.full(len(x), 1 / len(x), np.float32),
        )

    with ThreadPoolExecutor(8) as pool:
        records = [result for result in pool.map(match, pairs) if result is not None]
    if not records:
        return None
    data = {k: np.concatenate([r[k] for r in records]) for k in records[0]}
    data["median_depth"] = np.asarray(median, np.float32)
    data["edge_id"] = np.repeat(np.arange(len(records)), [len(r["a"]) for r in records])
    return data


def _grid_indices(uv, frames, source):
    xy = uv / np.array([source.w - 1, source.h - 1]) * [15, 8]
    lo = np.floor(xy).astype(int)
    lo = np.minimum(lo, [14, 7])
    f = xy - lo
    inds = np.stack(
        [
            frames * 144 + lo[:, 1] * 16 + lo[:, 0],
            frames * 144 + lo[:, 1] * 16 + lo[:, 0] + 1,
            frames * 144 + (lo[:, 1] + 1) * 16 + lo[:, 0],
            frames * 144 + (lo[:, 1] + 1) * 16 + lo[:, 0] + 1,
        ],
        1,
    )
    w = np.stack(
        [(1 - f[:, 0]) * (1 - f[:, 1]), f[:, 0] * (1 - f[:, 1]), (1 - f[:, 0]) * f[:, 1], f[:, 0] * f[:, 1]],
        1,
    )
    return (
        torch.as_tensor(inds, device=source.device),
        torch.as_tensor(w.astype(np.float32), device=source.device),
    )


def _reject_local_updates(edges, before, after, active):
    # Let a minority of noisy pairs disagree within a bounded error increase.
    finite = np.isfinite(after).all(axis=(1, 2))
    gain = (before - after) / np.maximum(before, [1.0, 0.02])
    safe = finite & (gain >= -0.08).all(axis=(1, 2))
    severe = ~finite | (gain < -0.25).any(axis=(1, 2))
    improved = safe & (gain[:, 0].mean(axis=1) >= 0.01)
    degree = np.bincount(edges.ravel(), minlength=len(active))
    supported = np.bincount(edges[safe].ravel(), minlength=len(active))
    failures = np.bincount(edges[severe].ravel(), minlength=len(active))
    wins = np.bincount(edges[improved].ravel(), minlength=len(active))
    return active & ((failures > 0) | (3 * supported < 2 * degree) | (wins < np.maximum(2, (degree + 1) // 2)))


def _optimize(source, diagnostics=None):
    data = _tracks(source)
    if data is None:
        return None
    pairs, offsets = np.unique(data["edge_id"], return_index=True)
    edge = np.column_stack([data["a"][offsets], data["b"][offsets]])
    validation = np.random.default_rng(29).random(len(pairs)) < 0.3
    train_edge, test_edge = edge[~validation], edge[validation]
    if not len(train_edge) or not len(test_edge):
        return None
    holdout = validation[data["edge_id"]]
    dev = source.device
    N = source.count
    D = {k: torch.as_tensor(v, device=dev) for k, v in data.items() if k not in ["median_depth", "edge_id"]}
    A = D["a"].long()
    B = D["b"].long()
    ia, wa = _grid_indices(data["uv_a"], data["a"], source)
    ib, wb = _grid_indices(data["uv_b"], data["b"], source)
    R0 = torch.as_tensor(source.poses[:, :3, :3], device=dev)
    t0 = torch.as_tensor(source.poses[:, :3, 3], device=dev)
    K = torch.as_tensor(source.K[:, [0, 1, 0, 1], [0, 1, 2, 2]].copy(), device=dev)
    median = torch.as_tensor(data["median_depth"], device=dev)
    edge = train_edge
    graph = coo_matrix(
        (np.ones(len(edge) * 2), (np.r_[edge[:, 0], edge[:, 1]], np.r_[edge[:, 1], edge[:, 0]])), shape=(N, N)
    )
    count, label = connected_components(graph, directed=False)
    anchors = np.array([np.flatnonzero(label == j)[0] for j in range(count)])
    train_degree = np.bincount(train_edge.ravel(), minlength=N)
    test_degree = np.bincount(test_edge.ravel(), minlength=N)
    eligible = (train_degree >= 2) & (test_degree >= 2)
    active = torch.as_tensor(eligible[:, None], dtype=torch.float32, device=dev)
    active[torch.as_tensor(anchors, device=dev)] = 0
    if not active.any():
        return None
    rot = torch.zeros((N, 3), device=dev, requires_grad=True)
    trans = torch.zeros((N, 3), device=dev, requires_grad=True)
    scale = torch.zeros((N, 1), device=dev, requires_grad=True)
    grid = torch.zeros((N, 9, 16), device=dev, requires_grad=True)
    params = [rot, trans, scale, grid]
    opt = torch.optim.Adam(params, lr=0.015)
    train = torch.as_tensor(np.flatnonzero(~holdout), device=dev)
    test = torch.as_tensor(np.flatnonzero(holdout), device=dev)
    generator = torch.Generator(device=dev).manual_seed(41)

    def state():
        w = torch.tanh(rot) * active * np.deg2rad(1.0)
        x, y, z = w.unbind(1)
        zero = torch.zeros_like(x)
        skew = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], 1).reshape(N, 3, 3)
        R = R0 @ torch.matrix_exp(skew)
        dt = torch.tanh(trans) * active * median[:, None] * 0.015
        t = t0 + dt
        ds = torch.tanh(scale) * active * 0.035
        g = torch.tanh(grid) * active[:, :, None] * 0.015
        return (R, t, ds, g, w, dt)

    def residual(ids, st):
        R, t, ds, g, _, _ = st
        a = A[ids]
        b = B[ids]
        flat = g.reshape(-1)
        da = D["d_a"][ids] * torch.exp(ds[a, 0] + (flat[ia[ids]] * wa[ids]).sum(1))
        db = D["d_b"][ids] * torch.exp(ds[b, 0] + (flat[ib[ids]] * wb[ids]).sum(1))
        p = torch.einsum("nij,nj->ni", R[a], D["ray_a"][ids] * da[:, None]) + t[a]
        q = torch.einsum("nij,nj->ni", R[b], D["ray_b"][ids] * db[:, None]) + t[b]
        qb = torch.einsum("nij,nj->ni", R[b].transpose(1, 2), p - t[b])
        qa = torch.einsum("nij,nj->ni", R[a].transpose(1, 2), q - t[a])
        uvb = qb[:, :2] / qb[:, 2:].clamp_min(1e-08) * K[b, :2] + K[b, 2:]
        uva = qa[:, :2] / qa[:, 2:].clamp_min(1e-08) * K[a, :2] + K[a, 2:]
        pixel = torch.cat([uvb - D["uv_b"][ids], uva - D["uv_a"][ids]], 1)
        depth = torch.stack([(qb[:, 2] - db) / db.clamp_min(1e-08), (qa[:, 2] - da) / da.clamp_min(1e-08)], 1)
        return (pixel, depth)

    validation_ids = np.flatnonzero(holdout)
    starts = np.r_[0, np.flatnonzero(np.diff(data["edge_id"][validation_ids])) + 1]

    @torch.no_grad()
    def assess():
        pixel, depth = residual(test, state())
        error = torch.stack([
            pixel.reshape(-1, 2, 2).norm(dim=2).mean(1),
            depth.abs().mean(1),
        ], dim=1).cpu().numpy()
        return np.stack([np.quantile(group, [0.5, 0.9], axis=0)
                         for group in np.split(error, starts[1:])])

    before = assess()

    def huber(x):
        return F.smooth_l1_loss(x, torch.zeros_like(x), reduction="none")

    adj = torch.as_tensor(edge[edge[:, 1] - edge[:, 0] == 1], device=dev)
    for _ in range(200):
        ids = train[torch.randint(len(train), (min(65536, len(train)),), device=dev, generator=generator)]
        st = state()
        pixel, depth = residual(ids, st)
        R, t, ds, g, w, dt = st
        weight = D["weight"][ids] * D["pair_weight"][ids]
        weight /= weight.mean()
        loss = ((huber(pixel / 1.5).mean(1) + huber(depth / 0.03).mean(1) * 0.5) * weight).mean()
        loss += (
            0.03 * (w / np.deg2rad(1.0)).square().mean()
            + 0.03 * (dt / median[:, None] / 0.02).square().mean()
            + 0.03 * (ds / 0.05).square().mean()
            + 0.025 * (g / 0.025).square().mean()
        )
        loss += (
            0.02 * ((g[:, :, 1:] - g[:, :, :-1]) / 0.02).square().mean()
            + 0.02 * ((g[:, 1:] - g[:, :-1]) / 0.02).square().mean()
        )
        if len(adj):
            loss += (
                0.015 * ((ds[adj[:, 0]] - ds[adj[:, 1]]) / 0.03).square().mean()
                + 0.01 * ((w[adj[:, 0]] - w[adj[:, 1]]) / np.deg2rad(0.7)).square().mean()
            )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        opt.step()
    for _ in range(N + 1):
        after = assess()
        rejected = _reject_local_updates(test_edge, before, after, active[:, 0].cpu().numpy() > 0)
        if not rejected.any():
            break
        active[torch.as_tensor(rejected, device=dev)] = 0
    if diagnostics is not None:
        diagnostics.update(
            accepted=bool(active.any()), accepted_frames=int(active.sum()), matches=len(data["a"]),
            held_out_edges=len(test_edge), held_out_matches=len(test),
            before=np.median(before, axis=0).tolist(), after=np.median(after, axis=0).tolist(),
        )
    if not active.any():
        return None
    with torch.no_grad():
        R, t, ds, g, _, _ = state()
        poses = source.poses.copy()
        poses[:, :3, :3] = R.cpu().numpy()
        poses[:, :3, 3] = t.cpu().numpy()
        return (poses, ds.detach(), g.detach())


def _apply_depth_field(source, index, logscale, loggrid):
    field = F.interpolate(
        loggrid[index][None, None], size=(source.h, source.w), mode="bilinear", align_corners=True
    )[0, 0].cpu().numpy() + float(logscale[index, 0])
    return source.frame(index)["depth"] * np.exp(field)


def _validate_dense_depth(
    index, original, candidate, depth, valid, edge, rgb, poses, intrinsic, xy, neighbors=None, *, boundary=None,
):
    h, w = original.shape
    k = intrinsic[index]
    normalized = (xy - k[:2, 2]) / k.diag()[:2]
    rays = torch.cat([normalized, torch.ones_like(normalized[..., :1])], dim=-1)
    trial = torch.stack([original, candidate])
    camera = rays[None] * trial[..., None]
    world = camera @ poses[index, :3, :3].T + poses[index, :3, 3]
    votes = torch.zeros_like(original, dtype=torch.int16)
    losses = torch.zeros_like(votes)
    last_vote = torch.full_like(votes, -1)
    reference = rgb[index].float() / 255
    if neighbors is None:
        neighbors = (index + offset for offset in (-24, -12, -6, -2, 2, 6, 12, 24))
    for j in neighbors:
        if j == index or not 0 <= j < len(depth):
            continue
        camera = (world - poses[j, :3, 3]) @ poses[j, :3, :3]
        z = camera[..., 2]
        k = intrinsic[j]
        uv = camera[..., :2] / z[..., None].clamp_min(1e-8) * k.diag()[:2] + k[:2, 2]
        x, y = uv.unbind(-1)
        grid = torch.stack([x * 2 / (w - 1) - 1, y * 2 / (h - 1) - 1], -1)
        observed = torch.cat([
            depth[j][None], rgb[j].permute(2, 0, 1).float() / 255,
            (valid[j] & ~edge[j]).float()[None],
            valid[j].float()[None],
        ])
        sample = F.grid_sample(observed[None].expand(2, -1, -1, -1), grid, align_corners=True)
        ref_z, colors, coverage = sample[:, 0], sample[:, 1:4], sample[:, 4]
        photo = (colors.permute(0, 2, 3, 1) - reference).abs().mean(-1)
        disagreement = (z - ref_z).abs() / ref_z.clamp_min(1e-8)
        baseline = (poses[index, :3, 3] - poses[j, :3, 3]).norm()
        supported = ((coverage > 0.999) & (z > 0) & (photo < 0.12) & (disagreement < 0.08)).all(0)
        supported &= baseline > original * 0.005
        gain = disagreement[0] - disagreement[1]
        win = supported & (gain > 0.002) & (photo[1] <= photo[0] + 0.005)
        loss = supported & ((gain < -0.002) | (photo[1] > photo[0] + 0.01))
        if boundary is not None:
            # A blurred boundary may have no valid original projection. Count
            # strong evidence for either surface and preserve conflicting pixels.
            strong = (sample[:, 5] > 0.999) & (z > 0) & (photo < 0.06) & (disagreement < 0.025)
            separate = (last_vote < 0) | (
                (poses[last_vote.long(), :3, 3] - poses[j, :3, 3]).norm(dim=-1) > original * 0.005
            )
            compare = baseline > original * 0.005
            win = torch.where(boundary, compare & separate & strong[1] & (~strong[0] | win), win)
            loss |= boundary & compare & strong[0] & ~strong[1]
        votes += win
        losses += loss
        last_vote[win] = j
    return torch.where((votes >= 2) & (losses == 0), candidate, original)


def _boundary_candidate(z, image, valid, edge):
    """Propose an existing surface depth at a color-supported discontinuity."""
    best_color = torch.full_like(z, torch.inf)
    other_surface = torch.zeros_like(valid)
    best_depth = z.clone()
    height, width = z.shape
    offsets = ((0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1))
    for dy, dx in ((dy * radius, dx * radius) for radius in (2, 4) for dy, dx in offsets):
        ys = slice(max(0, -dy), min(height, height - dy))
        xs = slice(max(0, -dx), min(width, width - dx))
        target = (ys, xs)
        sample = (slice(ys.start + dy, ys.stop + dy), slice(xs.start + dx, xs.stop + dx))
        color = (image[target] - image[sample]).abs().mean(-1)
        depth = z[sample]
        eligible = valid[sample] & ~edge[sample]
        relative = (depth - z[target]).abs() / z[target].clamp_min(1e-8)
        close = eligible & (relative >= 0.015) & (relative <= 0.2) & (color < best_color[target])
        best_color[target] = torch.where(close, color, best_color[target])
        best_depth[target] = torch.where(close, depth, best_depth[target])
        other_surface[target] |= eligible & (color >= 0.08) & (relative >= 0.015)
    proposed = valid & edge & (best_color < 0.035) & other_surface
    return torch.where(proposed, best_depth, z), proposed


@torch.no_grad()
def _refine_depth(source, poses, logscale, loggrid, *, validate=False, neighbors=None, sharpen=False, fuse=True):
    depth = []
    valid = []
    quality = []
    edge = []
    rgb = []
    for i in range(source.count):
        f = source.frame(i)
        d = _apply_depth_field(source, i, logscale, loggrid)
        ok = f["valid"]
        depth.append(np.where(ok, d, 0))
        valid.append(ok)
        quality.append(f["quality"])
        edge.append(cv2.dilate(f["edge"].astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        rgb.append(source.rgb(i))
    d = torch.as_tensor(np.asarray(depth, np.float32), device=source.device)
    valid = torch.as_tensor(np.asarray(valid), device=source.device)
    quality = torch.as_tensor(np.asarray(quality, np.float32), device=source.device)
    edge = torch.as_tensor(np.asarray(edge), device=source.device)
    rgb = torch.as_tensor(np.asarray(rgb), device=source.device)
    P = torch.as_tensor(poses, device=source.device)
    del depth
    yy, xx = torch.meshgrid(
        torch.arange(source.h, device=source.device),
        torch.arange(source.w, device=source.device),
        indexing="ij",
    )
    refined = []
    if validate:
        xy = torch.stack([xx, yy], dim=-1).to(d.dtype)
        intrinsic = torch.as_tensor(source.K.copy(), device=source.device, dtype=d.dtype)
    pool = lambda x: F.avg_pool2d(x[None, None], 5, 1, 2)[0, 0]
    for i in range(source.count):
        graph_views = neighbors[i] if neighbors is not None else ()
        use_graph = len(graph_views) >= 4
        fusion_views = graph_views[::2] if use_graph else (i + off for off in (-32, -16, -8, -4, 4, 8, 16, 32))
        validation_views = graph_views[1::2] if use_graph else None
        ki = source.K[i]
        z = d[i]
        if not fuse and not sharpen:
            refined.append(torch.where(valid[i], z, torch.as_tensor(source.depth[i], device=source.device)).cpu().numpy())
            continue
        cam = torch.stack(
            [(xx - float(ki[0, 2])) * z / float(ki[0, 0]), (yy - float(ki[1, 2])) * z / float(ki[1, 1]), z],
            -1,
        )
        world = cam @ P[i, :3, :3].T + P[i, :3, 3]
        values = [z]
        weights = [0.25 + 0.5 * quality[i]]
        supports = torch.zeros_like(z, dtype=torch.int16)
        last = torch.full_like(supports, -100)
        last_eye = torch.zeros_like(world)
        image = rgb[i].float() / 255
        gray = (image * torch.tensor([0.299, 0.587, 0.114], device=source.device)).sum(2)
        for j in fusion_views if fuse else ():
            if j == i or not 0 <= j < source.count:
                continue
            q = (world - P[j, :3, 3]) @ P[j, :3, :3]
            zj = q[:, :, 2]
            kj = source.K[j]
            u = q[:, :, 0] / zj.clamp_min(1e-08) * float(kj[0, 0]) + float(kj[0, 2])
            v = q[:, :, 1] / zj.clamp_min(1e-08) * float(kj[1, 1]) + float(kj[1, 2])
            inside = (
                valid[i] & ~edge[i] & (zj > 0) & (u >= 3) & (u < source.w - 4) & (v >= 3) & (v < source.h - 4)
            )
            grid = torch.stack([u * 2 / (source.w - 1) - 1, v * 2 / (source.h - 1) - 1], -1)[None]
            ref = F.grid_sample(d[j][None, None], grid, align_corners=True)[0, 0]
            x = u.round().long().clamp(0, source.w - 1)
            y = v.round().long().clamp(0, source.h - 1)
            ok = (
                inside
                & valid[j, y, x]
                & ~edge[j, y, x]
                & (quality[j, y, x] >= 0.15)
                & ((zj - ref).abs() <= ref * 0.05)
            )
            observed = F.grid_sample((rgb[j].float() / 255).permute(2, 0, 1)[None], grid, align_corners=True)[
                0
            ].permute(1, 2, 0)
            cal = ok & (quality[i] > 0.2)
            gain = torch.ones(3, device=source.device)
            if int(cal.sum()) > 100:
                gain = (
                    ((image[cal][::32] + 0.04) / (observed[cal][::32] + 0.04))
                    .median(0)
                    .values.clamp(0.85, 1.18)
                )
            observed = (observed * gain).clamp(0, 1)
            photo = pool((image - observed).abs().mean(2))
            g2 = (observed * torch.tensor([0.299, 0.587, 0.114], device=source.device)).sum(2)
            ma = pool(gray)
            mb = pool(g2)
            va = (pool(gray * gray) - ma * ma).clamp_min(0)
            vb = (pool(g2 * g2) - mb * mb).clamp_min(0)
            ncc = (pool(gray * g2) - ma * mb) / torch.sqrt((va * vb).clamp_min(1e-08))
            textured = (va > 0.02**2) & (vb > 0.02**2)
            ok &= (photo < 0.08) & (~textured | (ncc > 0.55))
            cj = torch.stack(
                [
                    (u - float(kj[0, 2])) * ref / float(kj[0, 0]),
                    (v - float(kj[1, 2])) * ref / float(kj[1, 1]),
                    ref,
                ],
                -1,
            )
            back = (cj @ P[j, :3, :3].T + P[j, :3, 3] - P[i, :3, 3]) @ P[i, :3, :3]
            bu = back[:, :, 0] / back[:, :, 2].clamp_min(1e-08) * float(ki[0, 0]) + float(ki[0, 2])
            bv = back[:, :, 1] / back[:, :, 2].clamp_min(1e-08) * float(ki[1, 1]) + float(ki[1, 2])
            ok &= ((bu - xx) ** 2 + (bv - yy) ** 2 <= 2.5**2) & ((back[:, :, 2] - z).abs() <= z * 0.05)
            independent = (last < 0) | ((last_eye - P[j, :3, 3]).norm(dim=2) >= z * 0.005)
            if use_graph:
                independent &= (P[i, :3, 3] - P[j, :3, 3]).norm() >= z * 0.005
            else:
                independent &= last != j // 8
            ok &= independent
            last[ok] = j // 8
            last_eye[ok] = P[j, :3, 3]
            supports += ok
            values.append(back[:, :, 2])
            weights.append((0.25 + 0.5 * quality[j, y, x]) * torch.exp(-photo / 0.08) * ok)
        values = torch.stack(values)
        weights = torch.stack(weights)
        ordered, order = values.sort(0)
        w = torch.gather(weights, 0, order)
        cum = w.cumsum(0)
        choice = (cum >= w.sum(0)[None] * 0.5).to(torch.int32).argmax(0)
        median = torch.gather(ordered, 0, choice[None])[0]
        new = torch.where(supports >= 2, median, z)
        new = torch.maximum(z * 0.97, torch.minimum(z * 1.03, new))
        boundary = None
        if sharpen:
            boundary_depth, boundary = _boundary_candidate(z, image, valid[i], edge[i])
            new = torch.where(boundary, boundary_depth, new)
        if validate and (new != z).any():
            new = _validate_dense_depth(
                i, z, new, d, valid, edge, rgb, P, intrinsic, xy, validation_views, boundary=boundary,
            )
        new = torch.where(valid[i], new, 0)
        refined.append(
            torch.where(valid[i], new, torch.as_tensor(source.depth[i], device=source.device)).cpu().numpy()
        )
    return np.stack(refined)


def _ga_depth_matches(source, matches, frame_names):
    """Sample the cached GA graph without extracting another set of features."""
    index = {name: i for i, name in enumerate(frame_names)}
    left = np.array([index[name] for name in matches["image_names_i"]], dtype=int)
    right = np.array([index[name] for name in matches["image_names_j"]], dtype=int)
    counts = np.asarray(matches["num_matches"])
    order = np.argsort(-counts, kind="stable")
    degree = np.zeros(source.count, dtype=int)
    selected = []
    for edge in order:
        a, b = left[edge], right[edge]
        if counts[edge] >= 12 and min(degree[a], degree[b]) < 12:
            selected.append(edge)
            degree[[a, b]] += 1

    records = []
    for edge in selected:
        a, b = left[edge], right[edge]
        step = max(1, (counts[edge] + 511) // 512)
        sample = slice(0, counts[edge], step)
        uv_a = matches["corr_points_i"][edge, sample].cpu().numpy()
        uv_b = matches["corr_points_j"][edge, sample].cpu().numpy()
        weight = matches["corr_weights"][edge, sample, 0].cpu().numpy()
        good = np.isfinite(weight) & (weight > 0)
        for uv in (uv_a, uv_b):
            good &= ((uv >= 1) & (uv <= [source.w - 2, source.h - 2])).all(axis=1)
        rays, depths = [], []
        for frame, uv in ((a, uv_a[good]), (b, uv_b[good])):
            x, y = np.rint(uv).astype(int).T
            f = source.frame(frame)
            depths.append(np.where(f["valid"][y, x] & ~f["edge"][y, x] &
                                   (f["quality"][y, x] >= 0.1), f["depth"][y, x], 0))
            k = source.K[frame]
            rays.append(np.column_stack(((uv - k[:2, 2]) / k.diagonal()[:2], np.ones(len(uv)))))
        valid = (depths[0] > 0) & (depths[1] > 0)
        n = int(valid.sum())
        if n >= 12:
            records.append(dict(
                a=np.full(n, a), b=np.full(n, b), edge_id=np.full(n, len(records)),
                ray_a=rays[0][valid], ray_b=rays[1][valid], d_a=depths[0][valid], d_b=depths[1][valid],
            ))
    return {key: np.concatenate([r[key] for r in records]) for key in records[0]} if records else None


def refine_depth_multiview(
    images, extrinsic, intrinsic, depth, confidence, *, match_outputs=None, frame_names=None,
    calibrate=True, fuse=True, sharpen=True,
):
    """Calibrate and fuse depth with fixed cameras from the preceding optimizer.

    The optional GA matches provide sparse triangulation targets. Dense fusion
    applies local corrections only where separate views support them.
    """
    diagnostics = dict(accepted=False, changed_pixels=0, triangulated_frames=0)
    if not (calibrate or fuse or sharpen) or len(images) < 2 or min(images.shape[-2:]) < 9:
        return depth, diagnostics
    w2c = np.broadcast_to(np.eye(4, dtype=np.float32), (len(images), 4, 4)).copy()
    w2c[:, :3] = extrinsic
    source = _Scene(
        images.float(), np.asarray(depth[..., 0], dtype=np.float32), confidence, np.linalg.inv(w2c), intrinsic,
    )
    scales = np.zeros(source.count, np.float32)
    neighbors = None
    if match_outputs is not None:
        data = _ga_depth_matches(source, match_outputs, frame_names)
        if data is not None:
            if calibrate:
                scales = _triangulated_scales(source, source.poses, data, split_by_frame=True)
            neighbors = [[] for _ in range(source.count)]
            _, starts = np.unique(data["edge_id"], return_index=True)
            for a, b in zip(data["a"][starts], data["b"][starts]):
                neighbors[a].append(b)
                neighbors[b].append(a)
            neighbors = [list(dict.fromkeys(views))[:12] for views in neighbors]
    diagnostics["triangulated_frames"] = int(np.count_nonzero(scales))
    logscale = torch.as_tensor(scales[:, None], device=source.device)
    grid = torch.zeros((source.count, 9, 16), device=source.device)
    candidate = _refine_depth(
        source, source.poses, logscale, grid, validate=True, neighbors=neighbors, fuse=fuse,
        sharpen=sharpen and match_outputs is not None,
    )[..., None]
    changed = sum(int(np.count_nonzero(np.isfinite(orig) & (new != orig)))
                  for orig, new in zip(depth, candidate))
    diagnostics.update(accepted=bool(changed), changed_pixels=changed)
    return (candidate if changed else depth), diagnostics


def _triangulated_scales(source, poses, data, *, split_by_frame=False):
    a, b = data["a"], data["b"]
    ra = np.einsum("nij,nj->ni", poses[a, :3, :3], data["ray_a"])
    rb = np.einsum("nij,nj->ni", poses[b, :3, :3], data["ray_b"])
    baseline = poses[b, :3, 3] - poses[a, :3, 3]
    aa = np.sum(ra * ra, axis=1)
    bb = np.sum(rb * rb, axis=1)
    ab = np.sum(ra * rb, axis=1)
    pa = np.sum(ra * baseline, axis=1)
    pb = np.sum(rb * baseline, axis=1)
    det = aa * bb - ab**2
    parallax = det > aa * bb * np.sin(np.deg2rad(5))**2
    denom = np.where(parallax, det, 1)
    za = (bb * pa - ab * pb) / denom
    zb = (ab * pa - aa * pb) / denom
    gap = np.linalg.norm(ra * za[:, None] - rb * zb[:, None] - baseline, axis=1)
    valid = parallax & (za > 0) & (zb > 0) & (gap < 0.003 * np.minimum(za, zb))
    valid &= (abs(za - data["d_a"]) < 0.2 * za) & (abs(zb - data["d_b"]) < 0.2 * zb)
    edge_ids = data["edge_id"][valid]
    frames = np.stack([a[valid], b[valid]], axis=1)
    log_ratio = np.log(np.stack([za[valid] / data["d_a"][valid], zb[valid] / data["d_b"][valid]], axis=1))
    rng = np.random.default_rng(29)
    held_out = rng.random(int(data["edge_id"].max()) + 1) < 0.3
    training = [[] for _ in range(source.count)]
    validation = [[] for _ in range(source.count)]
    starts = np.r_[0, np.flatnonzero(np.diff(edge_ids)) + 1, len(edge_ids)]
    for start, stop in zip(starts, starts[1:]):
        if stop - start < 12:
            continue
        group = validation if not split_by_frame and held_out[edge_ids[start]] else training
        for side, frame in enumerate(frames[start]):
            group[frame].append(log_ratio[start:stop, side])
    scales = np.zeros(source.count, np.float32)
    for i, (train, test) in enumerate(zip(training, validation)):
        if split_by_frame and len(train) >= 4:
            order = rng.permutation(len(train))
            split = max(2, round(0.3 * len(train)))
            test = [train[j] for j in order[:split]]
            train = [train[j] for j in order[split:]]
        if min(len(train), len(test)) < 2:
            continue
        step = np.clip(0.75 * np.median([np.median(edge) for edge in train]), -0.035, 0.035)
        if abs(step) < 0.002:
            continue
        before = np.stack([np.quantile(abs(edge), [0.5, 0.9]) for edge in test])
        after = np.stack([np.quantile(abs(edge - step), [0.5, 0.9]) for edge in test])
        votes = (before[:, 0] - after[:, 0] > 0.001).sum()
        if votes >= max(2, (len(test) + 1) // 2) and (after <= before + 0.002).all():
            scales[i] = step
    return scales


def refine_pose_depth(images, extrinsic, intrinsic, depth, confidence, diagnostics=None, *, dense=False, triangulated=False):
    """Refine OpenCV world-to-camera transforms and depth at the input resolution."""
    if diagnostics is not None:
        diagnostics.update(accepted=False, accepted_frames=0)
    if len(images) < 2 or min(images.shape[-2:]) < 9:
        return (extrinsic, depth)
    poses = np.broadcast_to(np.eye(4, dtype=np.float32), (len(images), 4, 4)).copy()
    poses[:, :3] = extrinsic
    source = _Scene(
        images.float(),
        np.asarray(depth[..., 0], dtype=np.float32),
        confidence,
        np.linalg.inv(poses),
        intrinsic,
    )
    if triangulated:
        data = _tracks(source)
        if data is None:
            return extrinsic, depth
        scales = _triangulated_scales(source, source.poses, data)
        if diagnostics is not None:
            diagnostics["triangulated_frames"] = int(np.count_nonzero(scales))
        if not scales.any():
            return extrinsic, depth
        result = (
            source.poses, torch.as_tensor(scales[:, None], device=source.device),
            torch.zeros((source.count, 9, 16), device=source.device),
        )
    else:
        with torch.enable_grad():
            result = _optimize(source, diagnostics)
        if result is None:
            if not dense:
                return extrinsic, depth
            result = (
                source.poses, torch.zeros((source.count, 1), device=source.device),
                torch.zeros((source.count, 9, 16), device=source.device),
            )
    poses, logscale, loggrid = result
    changed = (logscale[:, 0] != 0) | (loggrid != 0).any(dim=(1, 2))
    refined = depth.copy()
    for i in changed.nonzero().flatten().cpu().tolist():
        valid = source.frame(i)["valid"]
        refined[i, ..., 0][valid] = _apply_depth_field(source, i, logscale, loggrid)[valid]
    if dense:
        candidate = _refine_depth(source, poses, logscale, loggrid, validate=True)[..., None]
        if diagnostics is not None:
            diagnostics["dense_changed_pixels"] = int((candidate != refined).sum())
        refined = candidate
    pose_changed = np.any(poses != source.poses, axis=(1, 2))
    output = extrinsic
    if pose_changed.any():
        output = extrinsic.copy()
        output[pose_changed] = np.linalg.inv(poses[pose_changed])[:, :3]
    return output, depth if np.array_equal(refined, depth, equal_nan=True) else refined
