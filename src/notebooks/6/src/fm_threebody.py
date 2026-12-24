"""Static Fujita–Miyazawa force in the antisymmetric, momentum-space GEM basis.

Wave numbers are in fm^-1, Laplace nodes in fm², and fm_matrix returns MeV.
The equation numbers refer to formalism/FM3NF/fm_3nf_momentum.pdf.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from math import pi
from numbers import Integral

import numpy as np
from scipy.special import hyp1f1, roots_legendre

from basis import TWO_TZ
from fm_angular import angular_moment
from obep_kernel import HBARC
from projection import DUAL, gaussian


DEFAULT_FM_ORDER = 28


@dataclass(frozen=True)
class FMParameters:
    """Masses and vertex cutoffs in MeV; both pseudovector couplings dimensionless."""

    pion_mass_mev: float
    delta_gap_mev: float
    cutoff_n_mev: float
    cutoff_delta_mev: float
    f_pi_nn: float
    f_pi_n_delta: float

    def __post_init__(self):
        energies = (
            self.pion_mass_mev,
            self.delta_gap_mev,
            self.cutoff_n_mev,
            self.cutoff_delta_mev,
        )
        if not np.all(np.isfinite(energies)) or min(energies) <= 0:
            raise ValueError("FM pion mass, Delta gap and cutoffs must be finite and positive")
        if not np.all(np.isfinite([self.f_pi_nn, self.f_pi_n_delta])):
            raise ValueError("FM couplings must be finite")

    @property
    def prefactor(self):
        # Eq. (9.3): all remaining momenta and propagators use inverse fm.
        return (
            -2
            * self.f_pi_nn**2
            * self.f_pi_n_delta**2
            * HBARC**6
            / (9 * (2 * pi) ** 6 * self.pion_mass_mev**4 * self.delta_gap_mev)
        )


def pion_line_density(s, parameters):
    """Inverse Laplace transform of the monopole pair times the pion propagator."""
    pion, nuc, delta = (
        np.array([parameters.pion_mass_mev, parameters.cutoff_n_mev, parameters.cutoff_delta_mev])
        / HBARC
    ) ** 2
    numerator = (nuc - pion) * (delta - pion)
    s = np.asarray(s, dtype=float)
    if numerator == 0:
        return np.zeros_like(s)
    low, mid, high = sorted((pion, nuc, delta))
    # Convolution of three exponentials. Sort their rates, factor out exp(-low*s),
    # and evaluate the divided difference via two bounded integrals on [0,1]:
    # int u exp(-x u) du = 1F1(2;3;-x)/2 and int (1-u) exp(-x u) du = 1F1(1;3;-x)/2.
    # This form also covers coincident poles and the O(s^2) cancellation at the origin.
    a, d = mid - low, high - mid
    return (
        0.5
        * numerator
        * s**2
        * np.exp(-low * s)
        / (high - low)
        * (a * hyp1f1(2, 3, -a * s) + d * np.exp(-a * s) * hyp1f1(1, 3, -d * s))
    )


def _laplace_rule(parameters, order):
    # The scale lies between the pion and vertex length scales. Each line has
    # its own independent node; map (0,1) to (0,infinity) with its Jacobian.
    scale = HBARC**2 / (
        parameters.pion_mass_mev * np.sqrt(parameters.cutoff_n_mev * parameters.cutoff_delta_mev)
    )
    x, weights = roots_legendre(order)
    y = (x + 1) / 2
    nodes = scale * (y / (1 - y)) ** 2
    weights = weights * nodes / (y * (1 - y)) * pion_line_density(nodes, parameters)
    return nodes, weights


# q2, q3 in the fixed spectator-1 coordinates (k', K', k, K).
_TRANSFERS = np.array([[-1.0, -0.5, 1.0, 0.5], [1.0, -0.5, -1.0, 0.5]])


@lru_cache(maxsize=9)
def _native_transfers(bra_frame, ket_frame):
    # The Jacobian of both transformations is one. Use native momenta for
    # evaluating the same quadratic form so its four external widths are diagonal.
    bra_inverse = np.linalg.inv(np.reshape(DUAL[bra_frame], (2, 2)))
    ket_inverse = np.linalg.inv(np.reshape(DUAL[ket_frame], (2, 2)))
    return np.column_stack((_TRANSFERS[:, :2] @ bra_inverse, _TRANSFERS[:, 2:] @ ket_inverse))


def _covariances(inverse_widths, transfers, s, t):
    """Return (1/2) H^-1 projected onto the four native momenta and q2,q3, and pi^6/det(H)^1.5.

    inverse_widths has one row per bra/ket width pair. s,t have one column
    per integration point. The two rank-one updates in Eq. (5.5) reduce the
    determinant and inverse to two-dimensional algebra (matrix determinant lemma).
    """
    w = inverse_widths
    u, v = w * transfers[0], w * transfers[1]
    aa = (u @ transfers[0])[:, None]
    bb = (v @ transfers[1])[:, None]
    ab = (u @ transfers[1])[:, None]
    # Cauchy–Binet evaluates aa*bb-ab² without cancellation for narrow Gaussians.
    minor = sum(
        (transfers[0, i] * transfers[1, j] - transfers[0, j] * transfers[1, i]) ** 2
        * w[:, i]
        * w[:, j]
        for i, j in combinations(range(4), 2)
    )[:, None]
    det_ratio = 1 + s * aa + t * bb + s * t * minor
    inv = 1 / det_ratio
    integral = pi**6 * (np.prod(w, axis=1)[:, None] * inv) ** 1.5

    kk = s * (1 + t * bb) * inv
    ll = t * (1 + s * aa) * inv
    kl = -s * t * ab * inv
    # Use contiguous per-entry arrays in the Wick evaluation, which walks the
    # same covariance entry across many integration nodes and width pairs.
    cov = np.empty((6, 6, *det_ratio.shape))
    for i in range(4):
        ui, vi = u[:, i, None], v[:, i, None]
        for j in range(i + 1):
            uj, vj = u[:, j, None], v[:, j, None]
            value = (
                (w[:, i, None] if i == j else 0)
                - kk * ui * uj
                - ll * vi * vj
                - kl * (ui * vj + vi * uj)
            )
            cov[i, j] = cov[j, i] = 0.5 * value
        cov[i, 4] = cov[4, i] = 0.5 * ((1 + t * bb) * ui - t * ab * vi) * inv
        cov[i, 5] = cov[5, i] = 0.5 * ((1 + s * aa) * vi - s * ab * ui) * inv
    cov[4, 4] = 0.5 * (aa + t * minor) * inv
    cov[5, 5] = 0.5 * (bb + s * minor) * inv
    cov[4, 5] = cov[5, 4] = 0.5 * ab * inv
    return cov.transpose(2, 3, 0, 1), integral


def _width_data(channel):
    r, R = channel.widths()
    return np.column_stack((4 / r**2, 4 / R**2)), gaussian(channel, 0)[3]


def _integrate_pairs(bra, ket, inverse_widths, s, t, weights):
    total = np.zeros(len(inverse_widths))
    # W1 commutes with exchange of particles 2 and 3. Each external state
    # picks up the same minus sign from its antisymmetric pair. Thus (a,b)
    # equals (exchange(a),exchange(b)) after the two pion lines are exchanged.
    # The five terms with these multiplicities are exactly the nine of Eq. (4.2).
    for a, b, multiplicity in ((0, 0, 1), (0, 1, 2), (1, 0, 2), (1, 1, 2), (1, 2, 2)):
        cov, integral = _covariances(inverse_widths, _native_transfers(a, b), s, t)
        moments = angular_moment(bra, ket, a, b, cov)
        total += multiplicity * ((integral * moments) @ weights)
    return total


def fm_matrix(channels, system, parameters, order=DEFAULT_FM_ORDER):
    """Return all nine rearrangements of the FM 3NF in the v5 basis order, in MeV.

    Isospin symmetry gives the same strong matrix for both mirror nuclei.
    `order` is the number of Gauss–Legendre points per independent pion line.
    """
    if system not in TWO_TZ:
        raise ValueError("system must be 3H or 3He")
    if not channels or not isinstance(order, Integral) or order < 2:
        raise ValueError("expected nonempty GEM channels and an FM quadrature order >= 2")
    widths = [_width_data(ch) for ch in channels]
    offsets = np.cumsum([0] + [len(w) for w, _ in widths])
    matrix = np.zeros((offsets[-1], offsets[-1]))
    if parameters.prefactor == 0 or parameters.pion_mass_mev in (
        parameters.cutoff_n_mev, parameters.cutoff_delta_mev
    ):
        return matrix
    nodes, weights = _laplace_rule(parameters, order)
    s, t = np.repeat(nodes, order), np.tile(nodes, order)
    weights = np.outer(weights, weights).ravel()
    # Bound peak working memory independently of basis size. Every (s,t)
    # pair for a given matrix element is included before moving to the next.
    batch_size = max(1, 16384 // len(s))
    for i, (bra, (wi, ci)) in enumerate(zip(channels, widths)):
        for j in range(i + 1):
            ket = channels[j]
            wj, cj = widths[j]
            if i == j:
                rows, cols = np.tril_indices(len(wi))
            else:
                rows, cols = np.indices((len(wi), len(wj))).reshape(2, -1)
            for start in range(0, len(rows), batch_size):
                row, col = rows[start : start + batch_size], cols[start : start + batch_size]
                inverse_widths = np.column_stack((wi[row], wj[col]))
                values = _integrate_pairs(bra, ket, inverse_widths, s, t, weights)
                values *= parameters.prefactor * ci[row] * cj[col]
                matrix[offsets[i] + row, offsets[j] + col] = values
                matrix[offsets[j] + col, offsets[i] + row] = values
    if not np.all(np.isfinite(matrix)):
        raise FloatingPointError("nonfinite Fujita–Miyazawa matrix element")
    return matrix
