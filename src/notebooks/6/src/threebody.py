"""Fixed-pair l=L=0 projection and radial folding for the pionless three-body force."""

from dataclasses import replace
from math import factorial, pi, sqrt
from operator import index

import numpy as np
from scipy.special import exprel, gammainc, roots_legendre

from basis import coupled_spins
from projection import DUAL, gaussian


def _solid_coefficients(m, p0, P0, kK, sign, dual):
    """Coefficients of (pP)^m P_m(p-hat.P-hat) in t=1-sign*(k-hat.K-hat).

    Here k=cos(theta), K=sin(theta); homogeneity supplies rho^(2m) later.
    p0 and P0 are the signed collinear components at t=0.
    """
    a, b, c, d = dual
    previous = np.ones((1, len(kK)))
    if m == 0:
        return previous
    w = np.array([p0 * P0, -sign * (a * d + b * c) * kK])
    current = w.copy()
    dp2, dP2 = -2 * sign * a * b * kK, -2 * sign * c * d * kK
    uv = (p0**2 * P0**2, dp2 * P0**2 + dP2 * p0**2, dp2 * dP2)
    for order in range(1, m):
        new = np.zeros((order + 2, len(kK)))
        for j, coeff in enumerate(w):
            new[j : j + order + 1] += (2 * order + 1) * coeff * current
        for j, coeff in enumerate(uv):
            new[j : j + order] -= order * coeff * previous
        previous, current = current, new / (order + 1)
    return current


def _angle_integral(coefficients, x):
    """Integrate the solid polynomial times exp(-x*t/2) over 0 <= t <= 2."""
    value = coefficients[0, :, None] * (2 * exprel(-x))
    if len(coefficients) > 1:
        # Lower incomplete gamma moments at x>0; the Taylor limit includes x=0.
        small = x < 1e-4
        safe = np.where(small, 1.0, x)
        for j, coeff in enumerate(coefficients[1:], 1):
            moment = factorial(j) * gammainc(j + 1, safe) * (1 / safe) ** (j + 1)
            z = x[small]
            moment[small] = 1 / (j + 1) - z / (j + 2) + z**2 / (2 * (j + 3)) - z**3 / (6 * (j + 4))
            value += (2 ** (j + 1)) * coeff[:, None] * moment
    return value


def _spatial_legs(ch, omega, cutoff, exponent, radial, polar):
    """Integrate the fixed-frame l=L=0 orbital amplitude of one rearrangement.

    Write k=rho*cos(theta), K=rho*sin(theta). After extracting the Fourier
    constant, the coupled solid harmonic contributes (-1)^m sqrt(2m+1).
    Contracting both angular harmonics with Y00 gives the remaining factor
    8*pi²/(4*pi)² = 1/2. The polar integral in z=k-hat.K-hat, the projected
    Gaussian, and rho^(2m) constitute the orbital part of f in Eq. (4.3).
    """
    m = ch.ell
    dual = DUAL[omega]
    a, b, c, d = dual
    A, B, C, fourier = gaussian(ch, omega)
    r, R = ch.widths()
    nodes, weights = radial
    angles, angle_weights = polar
    log_scale = np.log(cutoff) + np.log(2) / 2
    tail = 75 + 4 * m
    with np.errstate(over="ignore"):
        log_reg_limit = log_scale + np.log(tail) / (2 * np.float64(exponent))
    result = np.empty(len(A))
    for i, cross in enumerate(C):
        # rho=sqrt(k²+K²), theta=atan2(K,k), all in the fixed pair frame.
        # Split at the ridge of the rotated Gaussian when the widths differ.
        center = np.arctan2(2 * abs(cross), B[i] - A[i]) / 2
        widths = np.array([center, pi / 2 - center])
        theta = np.r_[center * angles, center + widths[1] * angles]
        wtheta = np.repeat(widths, len(angles)) * np.tile(angle_weights, 2)
        co, si = np.cos(theta), np.sin(theta)
        sign = -1 if cross > 0 else 1
        p0, P0 = a * co + sign * b * si, c * co + sign * d * si
        decay = ((r[i] * p0) ** 2 + (R[i] * P0) ** 2) / 4
        coeff = _solid_coefficients(m, p0, P0, co * si, sign, dual)
        # Beyond this radius either the regulator or the largest possible
        # Gaussian at this theta is below exp(-tail).
        log_limit = np.minimum((np.log(tail) - np.log(decay)) / 2, log_reg_limit)
        limit = np.exp(log_limit)
        edges = [np.zeros_like(limit)]
        if exponent > 4:
            # Resolve either side of the radial step even for a very steep regulator.
            for offset in (-20 / exponent, 0.0):
                edges.append(np.exp(np.minimum(log_limit, log_scale + offset)))
        edges.append(limit)
        total = 0.0
        for lo, hi in zip(edges, edges[1:]):
            length = hi - lo
            rho = lo[:, None] + length[:, None] * nodes
            rho2 = rho**2
            with np.errstate(over="ignore", divide="ignore"):
                log_power = exponent * (2 * (np.log(rho) - log_scale))
            regulator = np.exp(-np.exp(np.minimum(log_power, 7.0)))
            # Scale out the angular peak before integrating in relative angle.
            x = (4 * abs(cross) * co * si)[:, None] * rho2
            projection = _angle_integral(coeff, x) * np.exp(-decay[:, None] * rho2)
            # k² K² dk dK = rho^5 cos²(theta) sin²(theta) d(rho) d(theta).
            integrand = rho ** (5 + 2 * m) * regulator * projection
            total += np.sum(wtheta * (co * si) ** 2 * length * np.sum(integrand * weights, axis=1))
        result[i] = total * fourier[i] * (-1) ** m * sqrt(2 * m + 1) / 2
    return result


def threebody_legs(channels, cutoff, exponent, nk=96, nK=96):
    """Return b[alpha,s] of Eq. (4.3), without 4*pi, for s=0 and 1.

    The projected f is sampled in hyperspherical coordinates of the fixed (k,K)
    quadrant. nk and nK set Gauss–Legendre orders per radius and angle interval.
    """
    if not np.isfinite(cutoff) or cutoff <= 0 or not np.isfinite(exponent) or exponent <= 0:
        raise ValueError("three-body cutoff and exponent must be positive and finite")
    if min(index(nk), index(nK)) < 2:
        raise ValueError("three-body quadrature requires at least two nodes per direction")
    meshes = []
    for count in (nk, nK):
        x, w = roots_legendre(count)
        meshes.append(((1 + x) / 2, w / 2))

    # Rows label the target pair (23), columns the pair in the source component.
    # The same orthogonal recoupling matrix applies to spin and isospin.
    spin_basis = np.array([
        [coupled_spins(o, s, 1, 1) for s in (0, 1)] for o in range(3)
    ])
    overlaps = spin_basis[0] @ spin_basis.transpose(0, 2, 1)
    spatial = {}
    blocks = []
    for ch in channels:
        block = np.zeros((ch.nr * ch.nR, 2))
        if ch.I == 0 and ch.two_S == 1:
            shape = replace(ch, s=0)
            for omega in (0, 1):
                if omega == 0 and ch.ell:
                    continue  # In its own frame a nonzero m is orthogonal to Y00 Y00.
                key = (shape, omega)
                if key not in spatial:
                    spatial[key] = _spatial_legs(ch, omega, cutoff, exponent, *meshes)
                weights = overlaps[omega, :, ch.s] * overlaps[omega, ::-1, ch.t]
                if omega == 1:
                    # k -> -k relates the third spatial projection to the second.
                    weights += (-1) ** ch.ell * overlaps[2, :, ch.s] * overlaps[2, ::-1, ch.t]
                block += spatial[key][:, None] * weights / sqrt(3)
        blocks.append(block)
    return np.concatenate(blocks, axis=0)
