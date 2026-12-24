"""Continuous Bonn-OBEPR potential in unphased (l,s)j momentum states.

Wave numbers in fm^-1, masses in MeV. The returned matrix uses k^2 dk and
has units MeV fm^3. See obep_2nf_momentum.pdf, Eqs. (2.2), (2.3), (3.3).
"""

from functools import lru_cache
from math import exp, lgamma, pi, sqrt

import numpy as np
from scipy.special import lpmv, roots_legendre

from basis import cg


HBARC = 197.3269601
MASS = (938.2720 + 939.5654) / 2
MESONS = ("pi", "eta", "sigma", "delta", "rho", "omega")


# Machleidt (1989), Table A.3, nonrelativistic configuration-space OBEPR. Cutoffs in MeV.
# Columns: pion cutoff, eta/delta/rho couplings, rho cutoff, omega coupling and cutoff.
BONN_MODELS = {
    "A": (1300.0, 2.0, 2.742, 1.2, 1200.0, 25.0, 1400.0),
    "B": (2000.0, 0.0, 6.729, 1.7, 1100.0, 28.0, 1300.0),
}
SIGMA_BY_ISOSPIN = {
    "A": ((710.0, 17.6205, 2000.0), (550.0, 8.7171, 2000.0)),
    "B": ((700.0, 16.0707, 2000.0), (550.0, 8.8322, 1400.0)),
}


def exchange_terms(t, model="A"):
    """Yield name, mass, g^2/(4 pi), cutoff, isospin eigenvalue, coefficients."""
    if t not in (0, 1):
        raise ValueError("pair isospin must be zero or one")
    if model not in BONN_MODELS:
        raise ValueError("expected Bonn-OBEPR model A or B")
    pion_cutoff, eta_g, delta_g, rho_g, rho_cutoff, omega_g, omega_cutoff = BONN_MODELS[model]
    isovector = 2 * t * (t + 1) - 3
    # Coefficients of 1, q^2, Q^2, q^2 sigma.sigma, q^2 S12, i S.(k'xk).
    ps = (0.0, 0.0, 0.0, -1 / 12, -1 / 12, 0.0)
    scalar = (-1.0, -1 / 8, 1 / 2, 0.0, 0.0, 1 / 2)
    yield "pi", 138.03, 14.9, pion_cutoff, isovector, ps
    if eta_g:
        yield "eta", 548.8, eta_g, 1500.0, 1.0, ps
    m_sigma, g_sigma, sigma_cutoff = SIGMA_BY_ISOSPIN[model][t]
    yield "sigma", m_sigma, g_sigma, sigma_cutoff, 1.0, scalar
    yield "delta", 983.0, delta_g, 2000.0, isovector, scalar
    for name, m, g, cutoff, iso, kappa in (
        ("rho", 769.0, rho_g, rho_cutoff, isovector, 6.1),
        ("omega", 782.6, omega_g, omega_cutoff, 1.0, 0.0),
    ):
        sq = (1 + kappa) ** 2
        coeff = (1.0, -(1 + 4 * kappa) / 8, 1.5, -sq / 6, sq / 12, (3 + 4 * kappa) / 2)
        yield name, m, g, cutoff, iso, coeff


def _harmonic(ell, m, x):
    """Real Y_lm(theta, phi=0), Condon–Shortley phase."""
    n = abs(m)
    norm = sqrt((2 * ell + 1) / (4 * pi)) * exp((lgamma(ell - n + 1) - lgamma(ell + n + 1)) / 2)
    phase = (-1) ** n if m < 0 else 1
    return phase * norm * lpmv(n, ell, x)


@lru_cache(maxsize=256)
def _spin_trace(s, j, lout, lin, nangle):
    """Angular traces of I, the three planar tensor terms, and i Sy, with weights."""
    x, weights = roots_legendre(nangle)
    projections = np.arange(-s, s + 1)
    # In ascending magnetic projection order: <m+1|S+|m>.
    raise_spin = np.diag(np.sqrt(s * (s + 1) - projections[:-1] * (projections[:-1] + 1)), -1)
    sx, i_sy = (raise_spin + raise_spin.T) / 2, (raise_spin - raise_spin.T) / 2
    sz = np.diag(projections)
    identity = np.eye(2 * s + 1)
    trace_subtraction = 2 * s * (s + 1) * identity
    operators = np.array(
        [
            identity,
            6 * sx @ sx - trace_subtraction,
            6 * (sx @ sz + sz @ sx),
            6 * sz @ sz - trace_subtraction,
            i_sy,
        ]
    )
    trace = np.zeros((len(operators), nangle))
    # With incoming k along z, its orbital m_l=0, hence pair m_j=m_spin.
    for m in range(-min(j, s), min(j, s) + 1):
        incoming = sqrt((2 * lin + 1) / (4 * pi)) * cg(2 * lin, 0, 2 * s, 2 * m, 2 * j, 2 * m)
        for mu in range(-s, s + 1):
            ml = m - mu
            if abs(ml) <= lout:
                outgoing = cg(2 * lout, 2 * ml, 2 * s, 2 * mu, 2 * j, 2 * m) * _harmonic(
                    lout, ml, x
                )
                trace += operators[:, mu + s, m + s, None] * (incoming * outgoing)
    trace *= (8 * pi * pi / (2 * j + 1)) * weights
    return x, trace


def partial_wave(
    s, j, t, lout, lin, kout, kin, nangle=64, *, mass=MASS, hbarc=HBARC, mesons=None, model="A"
):
    """Return <kout lout|(Bonn-OBEPR)^(sjt)|kin lin> on two radial grids.

    The first axis is the bra. Equal or unequal non-negative grid points are
    supported, including k=0. Fourier phases (-i)^l belong to the Gaussian
    amplitudes. mesons can select a subset of MESONS for independent checks.
    """
    if s not in (0, 1) or t not in (0, 1) or min(j, lout, lin) < 0:
        raise ValueError("invalid pair quantum numbers")
    if not all(isinstance(n, (int, np.integer)) for n in (s, j, t, lout, lin, nangle)):
        raise ValueError("pair quantum numbers and angular order must be integers")
    if nangle < 2 or min(mass, hbarc) <= 0 or not np.all(np.isfinite([mass, hbarc])):
        raise ValueError("invalid angular order, mass, or hbarc")
    kout, kin = (np.atleast_1d(np.asarray(grid, dtype=float)) for grid in (kout, kin))
    if any(k.ndim != 1 or not np.isfinite(k).all() or (k < 0).any() for k in (kout, kin)):
        raise ValueError("wave numbers must be non-negative finite one-dimensional grids")
    selected = MESONS if mesons is None else (mesons,) if isinstance(mesons, str) else tuple(mesons)
    if set(selected).difference(MESONS):
        raise ValueError("unknown meson")
    result = np.zeros((len(kout), len(kin)))
    if (
        (lout - lin) % 2
        or not all(abs(l - s) <= j <= l + s for l in (lout, lin))
        or not result.size
        or not selected
    ):
        return result

    x, (unit, tensor_xx, tensor_xz, tensor_zz, spin_y) = _spin_trace(s, j, lout, lin, nangle)
    sin_theta = np.sqrt((1 - x) * (1 + x))
    inv_mass2 = (hbarc / mass) ** 2
    spin_product = 2 * s * (s + 1) - 3
    k = kin[None, :, None]
    terms = [term for term in exchange_terms(t, model) if term[0] in selected]
    # Cap temporary array size even when testing very fine radial grids.
    nrows = max(1, 180000 // (len(kin) * nangle))
    for start in range(0, len(kout), nrows):
        out = kout[start : start + nrows, None, None]
        prod = k * out
        delta2 = (out - k) ** 2
        q2 = delta2 + 2 * prod * (1 - x)
        average2 = delta2 / 4 + prod * (1 + x) / 2
        qx, qz = out * sin_theta, out * x - k
        # q^2 S12 = 6(S.q)^2 - 2s(s+1)q^2, including the singlet.
        tensor = tensor_xx * qx * qx + tensor_xz * qx * qz + tensor_zz * qz * qz
        spin_orbit = -prod * sin_theta * spin_y
        block = result[start : start + nrows]
        for _, m, g, cutoff, iso, (c0, cq, cQ, cs, ct, cls) in terms:
            m2, cutoff2 = (m / hbarc) ** 2, (cutoff / hbarc) ** 2
            # hbarc * g^2/(2 pi)^3; g is tabulated as g^2/(4 pi).
            prefactor = hbarc * g * iso / (2 * pi * pi)
            exchange = prefactor * ((cutoff2 - m2) / (cutoff2 + q2)) ** 2 / (m2 + q2)
            correction = ((cq + spin_product * cs) * q2 + cQ * average2) * unit
            correction += ct * tensor + cls * spin_orbit
            block += np.sum(exchange * (c0 * unit + inv_mass2 * correction), axis=-1)
    return result
