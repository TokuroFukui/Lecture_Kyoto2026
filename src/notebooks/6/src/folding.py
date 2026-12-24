"""Numerical radial folding and independent Gaussian (n=2) closed form."""

from collections import defaultdict
from functools import lru_cache
from math import factorial, gamma, pi

import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.special import roots_legendre

from projection import gaussian, leg_labels, projected_polynomials


def radial_mesh(count, scale=1.0):
    if count < 2:
        raise ValueError("radial quadrature needs at least two points")
    x, w = roots_legendre(count)
    return scale * (1 + x) / (1 - x), 2 * scale * w / (1 - x) ** 2


@lru_cache(None)
def polar_table(v, h, end):
    """Smooth scaled polar integral on log(1+|z|), with the forward peak resolved."""
    grid = np.linspace(0, end, 1 + 125 * end)
    z = np.expm1(grid)
    x, w = roots_legendre(max(48, 12 + v + h))
    # t=1-cos(theta). The omitted exponential tail is below exp(-80).
    upper = np.minimum(2, 80 / np.maximum(z, 1))
    t = upper[:, None] * (1 + x) / 2
    integrand = (t * (2 - t)) ** v * (1 - t) ** h * np.exp(-z[:, None] * t)
    values = upper / 2 * (integrand @ w)
    if h % 2:
        values[0] = 0.0
    return make_interp_spline(grid, values, k=5)


def numerical_legs(ch, omega, polys, regulator, p, wp, K, labels):
    A, B, C, norm = gaussian(ch, omega)
    result = np.zeros((len(A), len(K), len(labels)))
    kp = K[:, None] * p
    radial = wp * p**2 * regulator.regulator(p)
    end = max(1, int(np.ceil(np.log1p(2 * np.max(abs(C)) * np.max(kp)))))
    # Each group shares a polar integral and the pair power, regardless of K power.
    groups = defaultdict(list)
    for (v, h, k), weights in polys.items():
        groups[v, h].append((k, weights))
    for start in range(0, len(A), 6):
        sl = slice(start, start + 6)
        aa, bb, cc = (v[sl, None, None] for v in (A, B, C))
        z = -2 * cc * kp
        ab = np.abs(z)
        logz = np.log1p(ab)
        # Positive square completion prevents overflow even at nearly collinear momenta.
        exponent = (
            aa * (p - np.abs(cc) / aa * K[:, None]) ** 2 + (bb - cc**2 / aa) * K[:, None] ** 2
        )
        envelope = np.exp(-exponent) * norm[sl, None, None] * radial
        for (v, h), terms in groups.items():
            angle = polar_table(v, h, end)(logz)
            if h % 2:
                angle *= np.sign(z)
            moment = (angle * envelope) @ (p ** (2 * v + h))
            for k, weights in terms:
                result[sl] += (moment * K**k)[:, :, None] * weights
    return result


def analytic_legs(ch, omega, polys, potential, labels):
    A, B, C, norm = gaussian(ch, omega)
    H = A + potential.cutoff**-2
    width = B - C * C / H
    coeff = defaultdict(lambda: np.zeros((len(A), len(labels))))
    for (v, h, k), weights in polys.items():
        # Integral over transverse radius, then moments of shifted longitudinal Gaussian.
        base = norm * factorial(v) * np.sqrt(pi) / (2 * H ** (v + 1.5))
        for i in range(h // 2 + 1):
            m = h - 2 * i
            value = (
                base * factorial(h) / (factorial(m) * factorial(i)) * (-C / H) ** m / (4 * H) ** i
            )
            coeff[k + m] += value[:, None] * weights
    return width, coeff


def coupling_matrix(potential, labels):
    matrix = np.zeros((len(labels), len(labels)))
    for sjt, left, right, strength in potential.terms():
        for i, (q, l, v, M, mh) in enumerate(labels):
            if (q, l, v) == (sjt, *left):
                j = labels.index((sjt, *right, M, mh))
                matrix[i, j] += strength
    return matrix


def numeric_matrix(channels, potential, npair, nspectator, labels, coupling):
    p, wp = radial_mesh(npair, potential.cutoff)
    K, wK = radial_mesh(nspectator)
    legs = []
    for ch in channels:
        projected = np.zeros((ch.nr * ch.nR, len(K), len(labels)))
        for omega in range(3):
            poly = projected_polynomials(ch, omega, labels)
            projected += numerical_legs(ch, omega, poly, potential, p, wp, K, labels)
        projected *= (np.sqrt(wK) * K)[None, :, None]
        legs.append(projected)
    legs = np.concatenate(legs, axis=0)
    size = len(legs)
    product = (legs @ coupling).reshape(size, -1) @ legs.reshape(size, -1).T
    return product


def analytic_matrix(channels, potential, labels, coupling):
    if potential.exponent != 2:
        raise ValueError("the finite Gaussian formula requires exponent n=2")
    groups = []
    for ch in channels:
        groups.append(
            [
                analytic_legs(
                    ch, omega, projected_polynomials(ch, omega, labels), potential, labels
                )
                for omega in range(3)
            ]
        )
    offsets = np.cumsum([0] + [ch.nr * ch.nR for ch in channels])
    matrix = np.zeros((offsets[-1], offsets[-1]))
    for i, bra in enumerate(groups):
        rows = slice(offsets[i], offsets[i + 1])
        for j, ket in enumerate(groups[: i + 1]):
            cols = slice(offsets[j], offsets[j + 1])
            block = matrix[rows, cols]
            for width_a, poly_a in bra:
                for width_b, poly_b in ket:
                    width = width_a[:, None] + width_b
                    for ka, fa in poly_a.items():
                        left = fa @ coupling
                        for kb, fb in poly_b.items():
                            order = (3 + ka + kb) / 2
                            block += (left @ fb.T) * (gamma(order) / 2) / width**order
            if i != j:
                matrix[cols, rows] = block.T
    return matrix


def strong_matrix(channels, potential, method="numeric", npair=96, nspectator=96):
    labels = leg_labels(potential)
    coupling = coupling_matrix(potential, labels)
    if method == "analytic":
        matrix = analytic_matrix(channels, potential, labels, coupling)
    elif method == "numeric":
        matrix = numeric_matrix(channels, potential, npair, nspectator, labels, coupling)
    else:
        raise ValueError("method must be numeric or analytic")
    # Three identical pairs, solid angle of K, average over both M values.
    return (3 * 4 * pi / 2) * ((matrix + matrix.T) / 2)
