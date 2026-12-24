"""Fold off-shell OBEP partial waves between cyclic GEM components (Eqs. 3.3, 5.1).

The direction of K is fixed to z as in the v4 projection. The unintegrated
pair leg contains Y_lm(k-hat), with neither a power of k nor a regulator.
"""

from collections import defaultdict
from functools import lru_cache
from math import pi
from operator import index

import numpy as np
from scipy.linalg.blas import dsyrk
from scipy.special import beta, roots_legendre

from obep_kernel import partial_wave
from folding import polar_table
from projection import gaussian, projected_polynomials


DEFAULT_JMAX = 8
DEFAULT_NPAIR = 128
DEFAULT_NSPECTATOR = 128
DEFAULT_NANGLE = 160


def _blocks(j):
    """Pauli-allowed incoming and outgoing pair waves at a fixed j."""
    for s in (0, 1):
        for t in (0, 1):
            waves = [l for l in range(abs(j - s), j + s + 1) if (l + s + t) % 2]
            if waves:
                yield (s, j, t), waves


def _radial_mesh(n, limit):
    """Gauss–Legendre in k/(1+k), terminating beyond the basis tail."""
    x, w = roots_legendre(n)
    half = limit / (2 * (1 + limit))
    t = half * (1 + x)
    return t / (1 - t), half * w / (1 - t) ** 2


@lru_cache(maxsize=256)
def _coefficients(channel, omega, labels):
    # v4 projects solid(l,m) instead of Y_lm. Remove k^l analytically,
    # monomial by monomial, avoiding the division close to k=0.
    monomials = defaultdict(list)
    for (v, h, k), vals in projected_polynomials(channel, omega, labels).items():
        for l in sorted({item[1] for item in labels}):
            active = np.array(
                [i for i, entry in enumerate(labels) if entry[1] == l and vals[i] != 0], dtype=int
            )
            if active.size and (omega != 0 or l == channel.ell):
                monomials[v, h].append((2 * v + h - l, k, active, vals[active]))
    return monomials


def axial_amplitudes(channel, omega, k, K, labels):
    """One rearrangement including 1/sqrt(3), axes (width, K, k, label).

    A label is ((s,j,t), l, l, 2*M, 2*m_spectator); both l entries match the
    convention of v4 projected_polynomials. Summing omega=0,1,2 yields the
    antisymmetrized axial leg. The spectator's orbital projection is zero at z.
    """
    k, K = np.asarray(k), np.asarray(K)
    terms = _coefficients(channel, omega, tuple(labels))
    A, B, C, norm = gaussian(channel, omega)
    result = np.zeros((len(A), len(K), len(k), len(labels)))
    if not terms:
        return result
    a, b, c = (val[:, None, None] for val in (A, B, C))
    spectator = K[:, None]
    z = -2 * c * spectator * k
    # exp(-Ak²-BK²+|z|) by positive square completion. All angular moments
    # below carry exp(-|z|) to avoid overflow at strongly asymmetric widths.
    envelope = norm[:, None, None] * np.exp(
        -a * (k - abs(c) / a * spectator) ** 2 - (b - c * c / a) * spectator**2
    )
    powers = {(p, q): k**p * spectator**q for group in terms.values() for p, q, _, _ in group}
    if omega:
        logz = np.log1p(abs(z))
        end = max(1, int(np.ceil(logz.max())))
    for (v, h), group in terms.items():
        if omega:
            moment = envelope * polar_table(v, h, end)(logz)
            if h % 2:
                moment *= np.sign(z)
        elif h % 2:
            continue
        else:
            moment = envelope * beta((h + 1) / 2, v + 1)
        for p, q, active, coeff in group:
            radial = moment * powers[p, q]
            for col, factor in zip(active, coeff):
                result[..., col] += factor * radial
    return result


def _signed_factors(sjt, waves, k, w, nangle, model):
    """Factors of the signed, generally indefinite, weighted pair kernel."""
    s, j, t = sjt
    half_measure = np.sqrt(w) * k
    size = len(k)
    matrix = np.empty((len(waves) * size,) * 2)
    for i, lo in enumerate(waves):
        rows = slice(i * size, (i + 1) * size)
        for b, li in enumerate(waves[: i + 1]):
            cols = slice(b * size, (b + 1) * size)
            value = partial_wave(s, j, t, lo, li, k, k, nangle, model=model)
            weighted = half_measure[:, None] * value * half_measure
            matrix[rows, cols] = weighted
            matrix[cols, rows] = weighted.T
    values, u = np.linalg.eigh((matrix + matrix.T) * 0.5)
    # Include every nonzero eigenvalue; this is a rearrangement of the mesh
    # contraction, not a low-rank fit to the potential.
    return [u[:, sign * values > 0] * np.sqrt(abs(values[sign * values > 0])) for sign in (1, -1)]


def _accumulate(result, legs, factors):
    """Sum signed outer products in the lower triangle of a Fortran-order matrix."""
    for sign, factor in zip((1.0, -1.0), factors):
        if factor.shape[1]:
            transformed = (legs @ factor).reshape(len(legs), -1)
            dsyrk(sign, transformed.T, trans=1, lower=1, beta=1.0, c=result, overwrite_c=1)


def strong_matrix(
    channels,
    *,
    jmax=DEFAULT_JMAX,
    npair=DEFAULT_NPAIR,
    nspectator=DEFAULT_NSPECTATOR,
    nangle=DEFAULT_NANGLE,
    on_j=None,
    model="A",
):
    """Return V12+V23+V31 in MeV, adding all two-body partial waves up to jmax.

    on_j(j, matrix) receives the cumulative symmetric matrix after each j.
    Quadratures include width-dependent rearrangement Gaussians at every node.
    """
    if not channels or index(jmax) < 0 or min(index(npair), index(nspectator), index(nangle)) < 2:
        raise ValueError("need at least one channel, jmax >= 0 and quadrature orders >= 2")
    all_widths = [gaussian(ch, o)[:3] for ch in channels for o in (0, 1)]
    # Marginal Gaussian bound in either radial variable after completing the
    # square in the other. Polynomial tails are negligible at this bound.
    tail = 90 + 3 * max(c.ell + c.L for c in channels)
    kmax = np.sqrt(tail / min(np.min(a - c * c / b) for a, b, c in all_widths))
    Kmax = np.sqrt(tail / min(np.min(b - c * c / a) for a, b, c in all_widths))
    k, wk = _radial_mesh(npair, kmax)
    K, wK = _radial_mesh(nspectator, Kmax)
    offsets = np.cumsum([0] + [ch.nr * ch.nR for ch in channels])
    dim = offsets[-1]
    result = np.zeros((dim, dim), order="F")
    for j in range(jmax + 1):
        labels = []
        groups = []
        for sjt, waves in _blocks(j):
            factors = _signed_factors(sjt, waves, k, wk, nangle, model)
            # Time reversal and positive parity make the two M contributions
            # equal. At M=+1/2 the target pair projection is M-m_spectator.
            for mh in (1, -1):
                if abs(1 - mh) > 2 * j:
                    continue
                start = len(labels)
                labels.extend((sjt, l, l, 1, mh) for l in waves)
                groups.append((slice(start, len(labels)), factors))
        # Bound the largest projected array to about 70 MiB for the full basis.
        step = max(1, min(len(K), 9_000_000 // (dim * len(k) * len(labels))))
        for start in range(0, len(K), step):
            sl = slice(start, min(start + step, len(K)))
            spec = K[sl]
            axial = np.empty((dim, len(spec), len(k), len(labels)))
            for ch, lo, hi in zip(channels, offsets, offsets[1:]):
                # The pair transposition maps component 2 to 3, with identical
                # projections onto Pauli-allowed (l,s,t). Both sign changes cancel.
                axial[lo:hi] = axial_amplitudes(ch, 0, k, spec, labels) + 2 * axial_amplitudes(
                    ch, 1, k, spec, labels
                )
            axial *= ((np.sqrt(12 * pi * wK[sl]) * spec)[:, None] * (np.sqrt(wk) * k))[
                None, :, :, None
            ]
            for columns, factors in groups:
                block = axial[..., columns].swapaxes(-1, -2)
                legs = np.ascontiguousarray(block).reshape(dim, len(spec), -1)
                _accumulate(result, legs, factors)
        if on_j is not None:
            on_j(j, np.tril(result) + np.tril(result, -1).T)
    return np.tril(result) + np.tril(result, -1).T
