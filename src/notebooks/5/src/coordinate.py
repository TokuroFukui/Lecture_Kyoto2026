"""Analytic six-dimensional Gaussian integrals in the frame of particles (2,3)."""

from functools import lru_cache
from math import comb, factorial, gamma, pi

import numpy as np

from basis import JACOBI, PROJECTIONS, TWO_TZ, coupled_spins, multiply, radial_norm, spin_orbital

# Product basis (+++, ++-, ... , ---). The spectator acts as the identity.
HBAR2_OVER_M = 41.47  # MeV fm^2
E2_MEV_FM = 197.32858 / 137.0359895  # HC / EC in the modify Fortran source
PP23 = np.diag([int(q[1:] == (-1, -1)) for q in PROJECTIONS])


@lru_cache(None)
def planar(channel, c):
    """Use r=(0,0,rho), R=(p,0,h) in a scalar matrix element."""
    terms = {}
    for key, spinor in spin_orbital(channel, c).items():
        if not (key[0] or key[1] or key[4]):
            terms[key[2], key[5], key[3]] = spinor
    return terms


def contraction(bra, ket):
    """Spin contraction and magnetic-substate average, leaving a real scalar polynomial."""
    out = {}
    for v, B in ket.items():
        for u, A in bra.items():
            key = tuple(i + j for i, j in zip(u, v))
            value = (np.vdot(A, B) / 2).real
            out[key] = out.get(key, 0.0) + value
    return {key: coeff for key, coeff in out.items() if abs(coeff) > 3e-16}


def squared_distance(g, d):
    return {(2, 0, 0): g * g, (1, 1, 0): 2 * g * d, (0, 2, 0): d * d, (0, 0, 2): d * d}


def integrated_polynomial(poly):
    """Convert rho^i h^j p^k to powers of eta', zeta and w=-xi/zeta."""
    coefficients = {}
    for (i, j, k), value in poly.items():
        for d in range(j // 2 + 1):
            m = j - 2 * d
            assert (i + m) % 2 == 0 and k % 2 == 0
            a, b = (i + m) // 2, d + k // 2
            factor = (
                comb(j, 2 * d)
                * factorial(2 * d)
                / (4**d * factorial(d))
                * gamma(a + 1.5)
                / gamma(1.5)
                * factorial(k // 2)
            )
            key = a, b, m
            coefficients[key] = coefficients.get(key, 0.0) + factor * value
    return {key: val for key, val in coefficients.items() if abs(val) > 3e-16}


class GaussianIntegral:
    """A block of radial pairs with common orbital labels and Jacobi transforms."""

    def __init__(self, eta, xi, zeta):
        self.zeta = zeta
        self.w = -xi / zeta
        self.eta_prime = eta + xi * self.w

    def evaluate(self, poly, gaussians=((0.0, 1.0),), *, inverse_radius=False):
        """Integrate poly times a radial Gaussian sum, optionally divided by |r_23|."""
        coeff = integrated_polynomial(poly)
        if not coeff:
            return 0.0
        order = max(a for a, b, m in coeff)
        radial = [0.0] * (order + 1)
        for mu, strength in gaussians:
            inv = 1 / (self.eta_prime + mu)
            value = strength * pi**3 * (inv / self.zeta) ** 1.5
            if inverse_radius:
                value = value / np.sqrt(inv)
            for a in range(order + 1):
                # E[r^(2a-1)] / E[r^(2a)] = sqrt(eta') Gamma(a+1)/Gamma(a+3/2).
                factor = gamma(a + 1) / gamma(a + 1.5) if inverse_radius else 1.0
                radial[a] = radial[a] + factor * value
                value = value * inv
        result = 0.0
        for (a, b, m), value in coeff.items():
            result = result + value * self.w**m / self.zeta**b * radial[a]
        return result


def quadratic(nu, lam, c):
    g, d, a, b = JACOBI[c]
    return g * g * nu + a * a * lam, g * d * nu + a * b * lam, d * d * nu + b * b * lam


def block(bra, ket):
    """Overlap, kinetic energy, and mirror 3He pp Coulomb block from v2."""
    r, R = bra.widths()
    na, la = 1 / r[:, None] ** 2, 1 / R[:, None] ** 2
    r, R = ket.widths()
    nb, lb = 1 / r[None, :] ** 2, 1 / R[None, :] ** 2
    scale = (
        radial_norm(bra.ell, na)
        * radial_norm(bra.L, la)
        * radial_norm(ket.ell, nb)
        * radial_norm(ket.L, lb)
    )
    mats = np.zeros((3, na.size, nb.size))

    # Under exchange of particles 2,3 both states change sign. This combines
    # the nine (bra,ket) channel pairs for V_23 into five equivalent groups.
    for a, b, multiplicity in ((0, 0, 1), (0, 1, 2), (1, 0, 2), (1, 1, 2), (1, 2, 2)):
        Ba = planar(bra, a)
        Bb = planar(ket, b)
        # Both mirror nuclei share the isoscalar blocks. Only 3He contains a pp pair.
        ia = coupled_spins(a, bra.t, 1, TWO_TZ["3He"])
        ib = coupled_spins(b, ket.t, 1, TWO_TZ["3He"])
        iso = ia @ ib
        ea, xa, za = quadratic(na, la, a)
        eb, xb, zb = quadratic(nb, lb, b)
        eta, xi, zeta = ea + eb, xa + xb, za + zb
        integral = GaussianIntegral(eta, xi, zeta)
        scalar = bra.I == ket.I and bra.two_S == ket.two_S
        if scalar:
            p = contraction(Ba, Bb)
            pp_weight = multiplicity * (ia @ PP23 @ ib)
            if abs(pp_weight) > 1e-14:
                mats[2] += pp_weight * E2_MEV_FM * integral.evaluate(p, inverse_radius=True)
        if a == 0 and scalar and abs(iso) > 1e-14:
            norm = integral.evaluate(p)
            mats[0] += multiplicity * iso * norm
            g, d, h, f = JACOBI[b]
            r2 = integral.evaluate(multiply(p, squared_distance(g, d)))
            R2 = integral.evaluate(multiply(p, squared_distance(h, f)))
            kinetic = HBAR2_OVER_M * (
                2 * nb * ((2 * ket.ell + 3) * norm - 2 * nb * r2)
                + 1.5 * lb * ((2 * ket.L + 3) * norm - 2 * lb * R2)
            )
            mats[1] += multiplicity * iso * kinetic
    return mats * scale


def matrices(channels):
    """Build common mirror-pair operators; the final slot is the Coulomb matrix for 3He."""
    offsets = np.cumsum([0] + [c.nr * c.nR for c in channels])
    full = np.zeros((3, offsets[-1], offsets[-1]))
    for i, bra in enumerate(channels):
        rows = slice(offsets[i], offsets[i + 1])
        for j, ket in enumerate(channels[: i + 1]):
            cols = slice(offsets[j], offsets[j + 1])
            values = block(bra, ket)
            if i == j:
                values = (values + values.transpose(0, 2, 1)) / 2
            full[:, rows, cols] = values
            if i != j:
                full[:, cols, rows] = values.transpose(0, 2, 1)
    return full
