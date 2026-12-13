"""Dynamic time warping (DTW) on a precomputed cost matrix, in plain NumPy and Python.

This replaces ``librosa.sequence.dtw`` for the calls pyCoreRelator makes (``dtw(C=..., subseq=...)`` and the
Sakoe-Chiba band), so pyCoreRelator does not need librosa, which pulls in numba (no pip wheels for Intel Macs).
It follows the same algorithm, step order and tie-breaking as librosa (Mueller, Fundamentals of Music Processing,
2015), so the accumulated cost matrix and warping path are the same.
"""
import numpy as np

_STEPS = ((1, 1), (0, 1), (1, 0))


def _fill_off_diagonal(x, radius, value):
    """librosa.util.fill_off_diagonal: set cells outside the Sakoe-Chiba band to ``value`` (in place)."""
    nx, ny = x.shape
    radius = int(np.round(radius * np.min(x.shape)))
    offset = np.abs(nx - ny)
    if nx < ny:
        idx_u = np.triu_indices_from(x, k=radius + offset)
        idx_l = np.tril_indices_from(x, k=-radius)
    else:
        idx_u = np.triu_indices_from(x, k=radius)
        idx_l = np.tril_indices_from(x, k=-radius - offset)
    x[idx_u] = value
    x[idx_l] = value


def dtw(C, subseq=False, global_constraints=False, band_rad=0.25):
    """Return ``(D, wp)``: the accumulated cost matrix and the warping path (rows run from the end back to the start)."""
    C = np.atleast_2d(C)
    if np.any(np.isnan(C)):
        raise ValueError("DTW cost matrix C has NaN values.")
    if global_constraints:
        C = np.copy(C)
        _fill_off_diagonal(C, band_rad, np.inf)
    n, m = C.shape
    # padded accumulated-cost matrix (one extra row and column of infinities) and step matrix
    D = np.full((n + 1, m + 1), np.inf)
    D[1, 1] = C[0, 0]
    if subseq:
        D[1, 1:] = C[0, :]
    steps = np.zeros((n + 1, m + 1), dtype=np.int32)
    steps[0, :] = 1
    steps[:, 0] = 2
    for i in range(1, n + 1):
        Di, Dp = D[i], D[i - 1]
        Ci = C[i - 1]
        si = steps[i]
        for j in range(1, m + 1):
            c = Ci[j - 1]
            best = Dp[j - 1] + c          # step (1, 1)
            k = 0
            v = Di[j - 1] + c             # step (0, 1)
            if v < best:
                best, k = v, 1
            v = Dp[j] + c                 # step (1, 0)
            if v < best:
                best, k = v, 2
            if best < Di[j]:              # keep the start cell C[0, 0] and the subsequence first row; ties keep the earlier step
                Di[j] = best
                si[j] = k
    D = D[1:, 1:]
    steps = steps[1:, 1:]

    if subseq:
        if np.all(np.isinf(D[-1])):
            raise ValueError("No valid sub-sequence warping path could be constructed.")
        cur = (n - 1, int(np.argmin(D[-1, :])))
    else:
        if np.isinf(D[-1, -1]):
            raise ValueError("No valid warping path could be constructed.")
        cur = (n - 1, m - 1)
    wp = [cur]
    while (subseq and cur[0] > 0) or (not subseq and cur != (0, 0)):
        s = _STEPS[steps[cur]]
        cur = (cur[0] - s[0], cur[1] - s[1])
        if min(cur) < 0:
            break
        wp.append(cur)
    wp = np.asarray(wp, dtype=int)
    if subseq and n > m:
        wp = np.fliplr(wp)
    if not subseq and tuple(wp[-1]) != (0, 0):
        raise ValueError("Unable to compute a full DTW warping path. You may want to try again with subseq=True.")
    return D, wp
