#!/usr/bin/env python3
import ctypes
import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import eigh

WORDS = 512
WINDOW = 4096
BATCH = 2048

PTR = ctypes.c_void_p
NATIVE = ctypes.CDLL(str(Path(__file__).with_name("narrows.so")))
NATIVE.open_fasta.argtypes = [ctypes.c_char_p]
NATIVE.open_fasta.restype = PTR
NATIVE.close_fasta.argtypes = [PTR]
NATIVE.close_fasta.restype = None
NATIVE.fasta_names.argtypes = [PTR]
NATIVE.fasta_names.restype = ctypes.c_char_p
NATIVE.fasta_links.argtypes = [PTR, ctypes.c_int, ctypes.POINTER(ctypes.c_size_t)]
NATIVE.fasta_links.restype = ctypes.POINTER(ctypes.c_int32)
NATIVE.next_fasta.argtypes = [PTR, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                             PTR, PTR, PTR, PTR]
NATIVE.next_fasta.restype = ctypes.c_int
NATIVE.merge_groups.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_size_t,
                                PTR, PTR, PTR, ctypes.c_float, ctypes.c_float,
                                PTR, PTR, PTR, PTR, PTR, PTR, PTR]
NATIVE.merge_groups.restype = None


def read_fasta(path, threads, expected):
    handle = NATIVE.open_fasta(os.fsencode(path))
    if not handle:
        raise OSError(f"cannot open FASTA {path}")
    names, lengths, counts, contrasts = [], [], [], []
    block_len = np.empty(BATCH, np.uint32)
    block_count = np.empty((BATCH, WORDS), np.uint16)
    block_contrast = np.empty((BATCH, WORDS), np.int16)
    sampled = np.empty(BATCH, np.uint8)
    try:
        while True:
            n = NATIVE.next_fasta(handle, BATCH, threads, max(1, expected // 16000),
                                  block_len.ctypes.data, block_count.ctypes.data,
                                  block_contrast.ctypes.data, sampled.ctypes.data)
            if not n:
                break
            if n < 0:
                raise OSError(f"error reading FASTA {path}")
            names.extend(NATIVE.fasta_names(handle).decode().splitlines())
            lengths.append(block_len[:n].copy())
            counts.append(block_count[:n].copy())
            contrasts.append(block_contrast[:n][sampled[:n] != 0])
        edge_count = ctypes.c_size_t()
        data = NATIVE.fasta_links(handle, threads, ctypes.byref(edge_count))
        if edge_count.value == ctypes.c_size_t(-1).value:
            raise OSError("failed to extract FASTA end overlaps")
        edges = np.empty((0, 3), np.int32)
        if edge_count.value:
            edges = np.ctypeslib.as_array(data, shape=(edge_count.value, 3)).copy()
    finally:
        NATIVE.close_fasta(handle)
    if not names:
        raise ValueError("FASTA contains no sequence")
    return names, np.concatenate(lengths), counts, np.concatenate(contrasts), edges


def composition(counts, lengths, contrasts):
    """Find composition directions that are stable between windows of a contig."""
    rng = np.random.default_rng(127)
    train_ids = np.flatnonzero(lengths >= WINDOW)
    if len(train_ids) < min(64, len(lengths)):
        train_ids = np.argsort(lengths)[-min(len(lengths), 1024):]
    if len(train_ids) > 16000:
        train_ids = rng.choice(train_ids, 16000, replace=False)
    train_ids.sort()
    training = []
    offset = 0
    for block in counts:
        slice_ids = train_ids[np.searchsorted(train_ids, offset):
                              np.searchsorted(train_ids, offset + len(block))]
        training.append(block[slice_ids - offset])
        offset += len(block)
    train = np.concatenate(training).astype(np.float32)
    scale = np.sqrt(train.sum(axis=0) / max(train.sum(), 1) + 0.00005)
    train /= np.maximum(train.sum(axis=1, keepdims=True), 1)
    train /= scale
    train -= train.mean(axis=0)
    between = (train.T @ train) / len(train)
    if len(contrasts) >= 8:
        delta = contrasts.astype(np.float32) / (WINDOW * np.sqrt(2) * scale)
        within = (delta.T @ delta) / len(delta)
        within *= 0.75
    else:
        within = np.zeros_like(between)
    within.flat[::WORDS + 1] += 0.40 / WINDOW
    dim = min(40, max(4, int(np.sqrt(len(train)))))
    eigen, basis = eigh(between, within, subset_by_index=[WORDS - dim, WORDS - 1],
                        check_finite=False)
    basis = np.ascontiguousarray(basis[:, ::-1] / scale[:, None], dtype=np.float32)
    eigen = np.maximum(eigen[::-1], 0.05)
    gain = np.sqrt(eigen / (1.0 + eigen)) * eigen**0.12
    gain /= np.sqrt(np.sum(gain**2))
    basis *= gain
    projection = np.empty((len(lengths), dim), np.float32)
    offset = 0
    for j, block in enumerate(counts):
        frequencies = block.astype(np.float32)
        frequencies /= np.maximum(frequencies.sum(axis=1, keepdims=True), 1)
        projection[offset:offset + len(block)] = frequencies @ basis
        offset += len(block)
        counts[j] = None
    projection -= np.median(projection, axis=0)
    return projection


def coverage(path, names, lengths):
    index = {name: i for i, name in enumerate(names)}
    with open(path) as fh:
        header = next(fh, "").split()
        n_samples = max(1, (len(header) - 3) // 2)
        means = np.full((len(names), n_samples), np.nan, np.float32)
        variance = np.full_like(means, np.nan)
        for line in fh:
            fields = line.split(None, 1)
            if len(fields) != 2 or (i := index.get(fields[0])) is None:
                continue
            row = np.fromstring(fields[1], dtype=np.float32, sep=" ")
            if len(row) >= 2 + 2 * n_samples:
                means[i] = row[2:2 + 2 * n_samples:2]
                variance[i] = row[3:2 + 2 * n_samples:2]
            elif len(row) >= 2:
                means[i, 0] = row[1]
    available = np.any(np.isfinite(means) & (means > 0), axis=0)
    means, variance = means[:, available], variance[:, available]
    observed = np.isfinite(means) & (means >= 0)
    means = np.where(observed, means, 0)
    variance = np.where(np.isfinite(variance), variance, means)
    variance = np.clip(variance, means * 0.7, means * 4 + 1)
    logs = np.log(means + 0.5)
    error = 0.033**2 + 90 * (variance + 0.2) / (
        np.maximum(lengths[:, None], 300) * (means + 0.5)**2)
    return logs, error.astype(np.float32), observed


def depth_distance(diff, error, observed, level_variance=0.085**2):
    """Separate common log fold change from disagreement across samples."""
    precision = np.divide(1, error, out=np.zeros_like(error), where=observed)
    total = precision.sum(axis=-1)
    average = np.sum(diff * precision, axis=-1) / np.maximum(total, 1e-8)
    shape = np.sum((diff - average[..., None])**2 * precision, axis=-1)
    shift = average**2 / (level_variance + 1 / np.maximum(total, 1e-8))
    return shape / np.maximum(1, observed.sum(axis=-1) - 1), shift


def merge_features(comp, dep, err, obs, lengths, left, right, scale,
                   level_variance, confidence=None):
    mass = np.minimum(lengths, 120000 if confidence is not None else 90000).astype(np.float32)
    total = lengths.astype(np.float64)
    c, d, e, o = (arr.copy(order="C") for arr in (comp, dep, err, obs))
    parent = np.empty(len(lengths), np.int32)
    left = np.asarray(left, dtype=np.int32, order="C")
    right = np.asarray(right, dtype=np.int32, order="C")
    NATIVE.merge_groups(len(lengths), comp.shape[1], dep.shape[1], len(left),
                        left.ctypes.data, right.ctypes.data,
                        None if confidence is None else confidence.ctypes.data,
                        scale, level_variance, c.ctypes.data, d.ctypes.data, e.ctypes.data,
                        o.ctypes.data, mass.ctypes.data, total.ctypes.data, parent.ctypes.data)
    return parent, c, d, e, o, mass, total


def physical_groups(comp, dep, err, obs, lengths, edges, level_variance):
    if not len(edges):
        return np.arange(len(lengths))
    degree = np.bincount(edges[:, :2].ravel(), minlength=2 * len(lengths))
    a, b = edges[:, 0] // 2, edges[:, 1] // 2
    ambiguity = np.sqrt(degree[edges[:, 0]] * degree[edges[:, 1]])
    sd, ld = depth_distance(dep[a] - dep[b], err[a] + err[b], obs[a] & obs[b], level_variance)
    cd = np.sum((comp[a] - comp[b])**2, axis=1)
    cd /= 0.65 + WINDOW / lengths[a] + WINDOW / lengths[b]
    cost = 0.46 * sd + 0.36 * ld + 0.40 * cd
    confidence = np.clip(edges[:, 2] / 90, 0.4, 2.2) / np.sqrt(ambiguity)
    keep = (cost < 9 + 4 * confidence) & ((edges[:, 2] >= 45) | (ambiguity <= 1))
    best_cost = np.full(2 * len(lengths), np.inf, np.float32)
    np.minimum.at(best_cost, edges[:, 0], cost)
    np.minimum.at(best_cost, edges[:, 1], cost)
    local_best = np.minimum(best_cost[edges[:, 0]], best_cost[edges[:, 1]])
    keep &= (ambiguity <= 1) | (cost < local_best + 3.0 + confidence)
    if dep.shape[1] >= 2:
        keep |= ((sd < 2.3) & (cd < 5.0) & (edges[:, 2] >= 69) &
                 (np.minimum(lengths[a], lengths[b]) < 12000) & (ambiguity <= 2))
    order = np.flatnonzero(keep)
    order = order[np.argsort((cost / (0.9 + confidence) - confidence)[order], kind="stable")]
    grouped = merge_features(comp, dep, err, obs, lengths, a[order], b[order],
                             1.0, level_variance, confidence[order].astype(np.float32))
    return grouped[0]


def condense(comp, dep, err, obs, lengths, groups):
    roots, inverse = np.unique(groups, return_inverse=True)
    n = len(roots)
    if n == len(lengths):
        return comp, dep, err, obs, lengths, inverse
    total = np.bincount(inverse, weights=lengths, minlength=n)
    bounded = np.minimum(lengths, 100000)
    weight = np.bincount(inverse, weights=bounded, minlength=n)
    x = np.empty((n, comp.shape[1]), np.float32)
    for j in range(comp.shape[1]):
        x[:, j] = np.bincount(inverse, weights=bounded * comp[:, j], minlength=n) / weight
    y, e, o = dep[roots].copy(), err[roots].copy(), obs[roots].copy()
    for j in range(dep.shape[1]):
        valid = bounded * obs[:, j]
        observed = np.bincount(inverse, weights=valid, minlength=n)
        o[:, j] = observed > 0
        observed = np.maximum(observed, 1)
        y[:, j] = np.bincount(inverse, weights=valid * dep[:, j], minlength=n) / observed
        e[:, j] = np.bincount(inverse, weights=valid * err[:, j], minlength=n) / observed
    return x, y, e, o, total, inverse


def calibrate(comp, dep, err, obs, lengths, edges):
    a, b = edges[:, 0] // 2, edges[:, 1] // 2
    eligible = (lengths[a] >= 5000) & (lengths[b] >= 5000) & (edges[:, 2] >= 45)
    a, b = a[eligible], b[eligible]
    if len(a) < 12:
        return 3.0, 0.085**2
    stride = max(1, len(a) // 24000)
    a, b = a[::stride], b[::stride]
    diff, error, observed = dep[a] - dep[b], err[a] + err[b], obs[a] & obs[b]
    sd, ld = depth_distance(diff, error, observed)
    good = (sd < 4) & (ld < 5)
    a, b = a[good], b[good]
    if len(a) < 12:
        return 3.0, 0.085**2
    delta = np.sum((comp[a] - comp[b])**2, axis=1)
    delta /= 0.52 + WINDOW / lengths[a] + WINDOW / lengths[b]
    comp_scale = np.clip(np.median(delta), 2.0, 7.0)
    level_variance = 0.085**2
    if dep.shape[1]:
        enough_depth = np.max(np.minimum(dep[a], dep[b]), axis=1) > np.log(3.5)
        reliable = enough_depth & (delta < 3.5 * comp_scale)
        if reliable.sum() >= 16:
            weighted = np.divide(1, error[good][reliable], out=np.zeros_like(error[good][reliable]),
                                 where=observed[good][reliable])
            precision = weighted.sum(axis=1).clip(1e-8)
            fold = np.abs((diff[good][reliable] * weighted).sum(axis=1) / precision)
            measured = (np.quantile(fold, 0.78) / 1.23)**2 - np.median(1 / precision)
            measured = np.clip(measured, 0.052**2, 0.14**2)
            blend = len(fold) / (len(fold) + 65)
            level_variance = (1 - blend) * level_variance + blend * measured
    return comp_scale, level_variance


def match_cost(cd, sd, ld, samples, recruitment=False):
    penalty = 3.0 * np.log1p(cd)
    cost = penalty + 0.46 * sd + 0.49 * ld
    if samples >= 2:
        differential = (1.15 if recruitment else 1.5) + 0.52 * penalty + 0.65 * sd + 0.77 * ld
        cost = np.minimum(cost, differential)
    if recruitment and samples >= 1:
        # Copy-number shifts can be consistent with the same differential profile.
        repeat = 2.1 + 1.20 * penalty + 0.65 * sd + 0.10 * ld
        if samples == 1:
            repeat += 1.8
        cost = np.minimum(cost, repeat)
    return cost


def embeddings(comp, dep, obs):
    sequence = comp[:, :min(10, comp.shape[1])]
    if not dep.shape[1]:
        return (sequence,)
    safe_dep = np.where(obs, dep, np.nan)
    median_depth = np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0
                             for col in safe_dep.T], dtype=np.float32)
    depth = np.where(obs, dep, median_depth)
    level = depth.mean(axis=1, keepdims=True)
    centered = (depth - level) / np.sqrt(depth.shape[1])
    abundance = np.column_stack((centered, level * 0.40))
    joint = np.column_stack((sequence * 0.45, centered * 3.7, level * 1.8))
    return joint, sequence, abundance


def edge_candidates(views, indices, threads):
    n = len(indices)
    if n <= 160:
        return np.triu_indices(n, k=1)
    from scipy.spatial import cKDTree

    parts = []
    left = np.arange(n, dtype=np.int64)[:, None]
    for j, (view, cut) in enumerate(zip(views, (25, 16, 20))):
        queries = view[indices]
        coordinates = queries
        reference = None
        sample = queries[::max(1, n // 512)]
        repeated = j == 2 or len(np.unique(sample, axis=0)) < len(sample) // 2
        if repeated:
            coordinates, reference = np.unique(queries, return_index=True, axis=0)
        if len(coordinates) <= 1:
            continue
        tree = cKDTree(coordinates, leafsize=24)
        near = tree.query(queries, k=min(cut, len(coordinates)), eps=0.24, workers=threads)[1]
        if reference is not None:
            near = reference[near]
        codes = np.minimum(left, near) * n + np.maximum(left, near)
        codes[left == near] = -1
        parts.append(codes.ravel())
    if not parts:
        return np.empty(0, np.int32), np.empty(0, np.int32)
    codes = np.unique(np.concatenate(parts))
    codes = codes[codes >= 0]
    return (codes // n).astype(np.int32), (codes % n).astype(np.int32)


def compare(x, y, e, o, strength, a, b, scale, level_variance):
    cd = np.sum((x[a] - x[b])**2, axis=-1)
    cd /= scale * (0.52 + WINDOW / strength[a] + WINDOW / strength[b])
    sd, ld = depth_distance(y[a] - y[b], e[a] + e[b], o[a] & o[b], level_variance)
    return cd, sd, ld


def candidate_bins(views, model_views, start, stop, threads, indices):
    n = len(model_views[0])
    if n <= 32:
        return np.broadcast_to(np.arange(n), (stop - start, n))
    parts = []
    for view, tree, cut in zip(views, indices, (12, 8, 9)):
        near = tree.query(view[start:stop], k=min(n, cut), eps=0.16, workers=threads)[1]
        parts.append(near)
    return np.column_stack(parts)


def split_depth_modes(roots, dep, err, obs, lengths, cluster_lengths, overlaps):
    """Separate well-supported depth modes within an otherwise coherent core."""
    if not dep.shape[1]:
        return False
    count = np.bincount(roots, minlength=len(roots))
    potential = np.flatnonzero((count >= 7) & (cluster_lengths >= 420000))
    if not len(potential):
        return False
    order = np.argsort(roots, kind="stable")
    starts = np.r_[0, np.cumsum(count)]
    a, b = overlaps.T
    same = roots[a] == roots[b]
    a, b = a[same], b[same]
    link_order = np.argsort(roots[a], kind="stable")
    a, b = a[link_order], b[link_order]
    link_starts = np.r_[0, np.cumsum(np.bincount(roots[a], minlength=len(roots)))]
    side = np.zeros(len(roots), bool)
    split_any = False
    for group in potential:
        members = order[starts[group]:starts[group + 1]]
        matrix = dep[members]
        active = (np.median(matrix, axis=0) > np.log(2.5)) & obs[members].all(axis=0)
        if not active.any():
            continue
        matrix = matrix[:, active]
        length = lengths[members]
        weight = np.minimum(length, 100000)
        center = np.average(matrix, axis=0, weights=weight)
        noise = np.sqrt(np.median(err[members][:, active], axis=0) + 0.027**2)
        normalized = (matrix - center) / noise
        scatter = normalized.T @ (normalized * weight[:, None])
        _, vectors = np.linalg.eigh(scatter)
        coordinate = normalized @ vectors[:, -1]
        ranked = np.argsort(coordinate, kind="stable")
        coordinate = coordinate[ranked]
        weight = weight[ranked]
        cumulative = np.cumsum(weight)[:-1]
        whole = weight.sum()
        left_bp = np.cumsum(length[ranked])[:-1]
        min_bp = max(160000, 0.22 * length.sum())
        interior = (left_bp >= min_bp) & (length.sum() - left_bp >= min_bp)
        interior[:1] = False
        interior[-1:] = False
        if not interior.any():
            continue
        sq = np.sum(weight * coordinate**2)
        if sq <= 0:
            continue
        between = np.cumsum(weight * coordinate)[:-1]**2 * (1 / cumulative + 1 / (whole - cumulative))
        valley = np.diff(coordinate)
        eligible = interior & (between >= 0.73 * sq) & (valley >= 0.92)
        if not eligible.any():
            continue
        boundary = np.argmax(np.where(eligible, between, -1))
        if (between[boundary] * (1 / cumulative[boundary] + 1 / (whole - cumulative[boundary]))) < 7.5:
            continue
        right = members[ranked[boundary + 1:]]
        side[right] = True
        links = slice(link_starts[group], link_starts[group + 1])
        crosses = np.any(side[a[links]] != side[b[links]])
        side[right] = False
        if crosses:
            continue
        if group in right:
            right = members[ranked[:boundary + 1]]
        roots[right] = right[0]
        split_any = True
    return split_any


def cluster(comp, dep, err, obs, lengths, threads, scale, level_variance, overlaps):
    views = embeddings(comp, dep, obs)
    anchors = np.flatnonzero(lengths >= 6000)
    if len(anchors) < 4 or lengths[anchors].sum() < 0.57 * lengths.sum():
        ordered = np.sort(lengths)
        bp_quantile = ordered[np.searchsorted(np.cumsum(ordered), 0.31 * lengths.sum())]
        anchors = np.flatnonzero(lengths >= np.clip(bp_quantile, 1300, 4500))
    if not len(anchors):
        anchors = np.array([np.argmax(lengths)])
    x, y, anchor_error, anchor_obs, size = (arr[anchors] for arr in (comp, dep, err, obs, lengths))
    left, right = edge_candidates(views, anchors, threads)
    candidates = []
    for start in range(0, len(left), 160000):
        sl = slice(start, start + 160000)
        distance = compare(x, y, anchor_error, anchor_obs, size, left[sl], right[sl], scale,
                           level_variance)
        scores = match_cost(*distance, dep.shape[1])
        acceptable = scores <= 6.2
        candidates.append((np.flatnonzero(acceptable) + start, scores[acceptable]))
    if candidates:
        ids, scores = (np.concatenate(a) for a in zip(*candidates))
        order = ids[np.argsort(scores, kind="stable")]
    else:
        order = np.empty(0, dtype=int)
    roots, c, d, e, o, mass, total = merge_features(
        x, y, anchor_error, anchor_obs, size, left[order], right[order], scale, level_variance)
    if dep.shape[1] and len(anchors) >= 7:
        anchor_index = np.full(len(lengths), -1, np.int32)
        anchor_index[anchors] = np.arange(len(anchors))
        core_overlaps = anchor_index[overlaps]
        core_overlaps = core_overlaps[(core_overlaps >= 0).all(axis=1)]
        if split_depth_modes(roots, y, anchor_error, anchor_obs, size, total, core_overlaps):
            c, d, e, o, total, roots = condense(x, y, anchor_error, anchor_obs, size, roots)
            mass = np.bincount(roots, weights=np.minimum(size, 90000), minlength=len(total))
    groups = np.unique(roots)
    primary = groups[total[groups] >= 85000]
    if not len(primary):
        primary = groups
    model_views = embeddings(c[primary], d[primary], o[primary])
    indices = []
    if len(primary) > 32:
        from scipy.spatial import cKDTree

        indices = [cKDTree(view, leafsize=24) for view in model_views]
    labels = np.full(len(lengths), -1, np.int32)
    for start in range(0, len(lengths), 2500):
        stop = min(start + 2500, len(lengths))
        batch = slice(start, stop)
        cand = primary[candidate_bins(views, model_views, start, stop, threads, indices)]
        cd = np.sum((comp[batch, None] - c[cand])**2, axis=-1)
        cd /= scale * (0.52 + WINDOW / lengths[batch, None] + WINDOW / mass[cand])
        sd, ld = depth_distance(dep[batch, None] - d[cand], err[batch, None] + e[cand],
                                obs[batch, None] & o[cand], level_variance)
        cost = match_cost(cd, sd, ld, dep.shape[1], recruitment=True)
        row = np.arange(stop - start)
        win = np.argmin(cost, axis=1)
        best, label = cost[row, win], cand[row, win]
        runner_up = np.min(np.where(cand == label[:, None], np.inf, cost), axis=1)
        limit = np.minimum(9.8, 5.8 + 0.25 * runner_up)
        labels[batch] = np.where((best <= limit) & (lengths[batch] >= 750), label, -1)

    core = np.isin(roots, primary)
    labels[anchors[core]] = roots[core]
    if not np.any(labels >= 0):
        labels[np.argmax(lengths)] = 0
    return labels


def recruit_overlaps(labels, unit, x, y, e, o, lengths, edges, scale, level_variance):
    missing = labels < 0
    if not missing.any() or not len(edges):
        return
    first, second = unit[edges[:, 0] // 2], unit[edges[:, 1] // 2]
    useful = missing[first] != missing[second]
    first, second = first[useful], second[useful]
    target = np.where(missing[first], first, second)
    source = np.where(missing[first], second, first)
    bin_id = labels[source]
    assigned = ~missing
    bin_length = np.bincount(labels[assigned], weights=lengths[assigned])
    sd, ld = depth_distance(y[target] - y[source], e[target] + e[source], o[target] & o[source],
                            level_variance)
    delta = np.sum((x[target] - x[source])**2, axis=1)
    delta /= scale * (0.52 + WINDOW / lengths[target] + WINDOW / lengths[source])
    end_degree = np.bincount(edges[:, :2].ravel(), minlength=2 * len(unit))
    ends = edges[useful]
    degree = np.sqrt(end_degree[ends[:, 0]] * end_degree[ends[:, 1]])
    vote = np.minimum(2.0, ends[:, 2] / 67) / degree
    vote *= np.exp(-0.18 * np.minimum(delta, 40) - 0.25 * sd - 0.027 * ld)
    keep = (vote > 0.17) & (lengths[target] <= np.minimum(50000, 0.11 * bin_length[bin_id]))
    target, bin_id, vote = target[keep], bin_id[keep], vote[keep]
    if not len(target):
        return

    # Count independent contacts together without iterating over all contigs.
    radix = len(bin_length)
    codes, inverse = np.unique(target.astype(np.int64) * radix + bin_id, return_inverse=True)
    votes = np.bincount(inverse, weights=vote)
    target, bin_id = codes // radix, codes % radix
    best = np.zeros(len(labels), np.float32)
    np.maximum.at(best, target, votes)
    competitive = votes >= 0.52 * best[target]
    count = np.bincount(target[competitive], minlength=len(labels))
    accept = (votes >= 0.57) & competitive & (count[target] == 1)
    labels[target[accept]] = bin_id[accept]


def main():
    fasta, depth, _manifest, output, threads = sys.argv[1:]
    threads = int(threads)
    if threads <= 0:
        raise ValueError("threads must be a positive integer")
    expected = os.path.getsize(depth) // 96
    names, lengths, counts, contrasts, edges = read_fasta(fasta, threads, expected)
    comp = composition(counts, lengths, contrasts)
    del counts, contrasts
    dep, err, obs = coverage(depth, names, lengths)
    scale, level_variance = calibrate(comp, dep, err, obs, lengths, edges)
    groups = physical_groups(comp, dep, err, obs, lengths, edges, level_variance)
    x, y, e, o, size, inverse = condense(comp, dep, err, obs, lengths, groups)
    linked = inverse[edges[edges[:, 2] >= 65, :2] // 2]
    linked = linked[linked[:, 0] != linked[:, 1]]
    labels = cluster(x, y, e, o, size, threads, scale, level_variance, linked)
    recruit_overlaps(labels, inverse, x, y, e, o, size, edges, scale, level_variance)
    with open(output, "w") as fh:
        fh.writelines(f"{name}\tnarrows_{bin_id + 1}\n"
                      for name, bin_id in zip(names, labels[inverse]) if bin_id >= 0)


if __name__ == "__main__":
    main()
