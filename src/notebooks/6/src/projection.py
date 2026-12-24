"""Project each Fourier-transformed Jacobi Gaussian with the spectator along z."""

from collections import defaultdict
from functools import lru_cache
from math import gamma, sqrt

import numpy as np

from basis import JACOBI, add_scaled, cg, coupled_spins, multiply, radial_norm, solid

DUAL = tuple((d, -c, -b, a) for a, b, c, d in JACOBI)  # det D = 1


def leg_labels(potential):
    legs = sorted(
        {(sjt, l, power) for sjt, left, right, _ in potential.terms() for l, power in (left, right)}
    )
    return [
        (sjt, l, power, two_M, mh)
        for sjt, l, power in legs
        for two_M in (-1, 1)
        for mh in (-1, 1)
        if abs(two_M - mh) <= 2 * sjt[1]
    ]


@lru_cache(None)
def orbital(ell, L, I, omega, m):
    a, b, c, d = DUAL[omega]
    result = {}
    for mu in range(-ell, ell + 1):
        nu = m - mu
        weight = cg(2 * ell, 2 * mu, 2 * L, 2 * nu, 2 * I, 2 * m)
        if weight:
            poly = multiply(solid(ell, mu, a, b), solid(L, nu, c, d))
            add_scaled(result, poly, weight)
    return {key: val for key, val in result.items() if not (key[3] or key[4])}


@lru_cache(None)
def angular_terms(ell, L, I, omega, l, m, power):
    """Azimuthally integrated product in p_perp^(2v) p_z^h K^k."""
    target = {key: val.conjugate() for key, val in solid(l, m, 1, 0).items()}
    poly = multiply(target, orbital(ell, L, I, omega, m))
    if power == l + 2:
        p2 = {tuple(2 if i == axis else 0 for i in range(6)): 1 for axis in range(3)}
        poly = multiply(poly, p2)
    else:
        assert power == l
    result = defaultdict(complex)
    for (i, j, h, _, _, k), val in poly.items():
        if i % 2 or j % 2:
            continue
        v = (i + j) // 2
        azimuth = 2 * gamma((i + 1) / 2) * gamma((j + 1) / 2) / gamma(v + 1)
        result[v, h, k] += azimuth * val
    return result


def projected_polynomials(ch, omega, labels):
    """One vector of coefficients per monomial, including the cyclic 1/sqrt(3)."""
    result = defaultdict(lambda: np.zeros(len(labels)))
    for index, ((s, j, t), l, power, two_M, mh) in enumerate(labels):
        rho = two_M - mh
        spin = coupled_spins(0, s, ch.two_S, ch.two_S) @ coupled_spins(
            omega, ch.s, ch.two_S, ch.two_S
        )
        iso = coupled_spins(0, t, 1, 1) @ coupled_spins(omega, ch.t, 1, 1)
        for m in range(-min(l, ch.I), min(l, ch.I) + 1):
            sigma = rho - 2 * m
            ms = sigma + mh
            recouple = (
                cg(2 * l, 2 * m, 2 * s, sigma, 2 * j, rho)
                * cg(2 * s, sigma, 1, mh, ch.two_S, ms)
                * cg(ch.two_S, ms, 2 * ch.I, 2 * m, 1, two_M)
            )
            factor = spin * iso * recouple / sqrt(3)
            if abs(factor) < 1e-15:
                continue
            for key, z in angular_terms(ch.ell, ch.L, ch.I, omega, l, m, power).items():
                if abs(z.imag) > 1e-12:
                    raise ArithmeticError("unexpected imaginary axial coefficient")
                result[key][index] += factor * z.real
    return {key: value for key, value in result.items() if np.any(abs(value) > 1e-14)}


def gaussian(ch, omega):
    r, R = ch.widths()
    nu, lam = r**-2, R**-2
    a, b, c, d = DUAL[omega]
    u, v = r * r / 4, R * R / 4
    A, B, C = u * a * a + v * c * c, u * b * b + v * d * d, u * a * b + v * c * d
    fourier = (
        (-1) ** ((ch.ell + ch.L) // 2)
        * radial_norm(ch.ell, nu)
        * radial_norm(ch.L, lam)
        / ((2 * nu) ** (ch.ell + 1.5) * (2 * lam) ** (ch.L + 1.5))
    )
    return A, B, C, fourier
