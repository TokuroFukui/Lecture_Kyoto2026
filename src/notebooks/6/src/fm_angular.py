"""Exact Cartesian Gaussian moments of the static Fujita–Miyazawa numerator."""

from collections import Counter
from functools import lru_cache
from itertools import product
from math import factorial, prod

import numpy as np

from basis import cg, coupled_spins, solid


@lru_cache(None)
def _solid_tensor(ell, m):
    """Symmetric Cartesian tensor whose contraction with ell copies of k gives k^ell Y_lm."""
    polynomial = solid(ell, m, 1, 0)
    tensor = np.empty((3,) * ell, complex)
    for indices in np.ndindex(tensor.shape):
        powers = tuple(indices.count(axis) for axis in range(3))
        multiplicity = factorial(ell) // prod(factorial(i) for i in powers)
        tensor[indices] = polynomial.get(powers + (0, 0, 0), 0) / multiplicity
    return tensor.ravel()


@lru_cache(None)
def _spin_tensor(labels, arrangement):
    """Eq. (3.5), with two native Jacobi vector arguments and M=+1/2."""
    ell, L, I, s, two_S, _ = labels
    result = np.zeros((3**ell, 3**L, 8), complex)
    for m, n in product(range(-ell, ell + 1), range(-L, L + 1)):
        mI = m + n
        mS = 1 - 2 * mI
        weight = cg(2 * ell, 2 * m, 2 * L, 2 * n, 2 * I, 2 * mI) * cg(
            two_S, mS, 2 * I, 2 * mI, 1, 1
        )
        if weight:
            spin = coupled_spins(arrangement, s, two_S, mS)
            result += weight * np.einsum(
                "i,j,s->ijs", _solid_tensor(ell, m), _solid_tensor(L, n), spin
            )
    return result.reshape(-1, 8)


@lru_cache(None)
def _pauli_operators():
    """Spin and isospin use the same ordered product basis (+++, ++-, ...)."""
    identity = np.eye(2)
    pauli = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    pair = np.empty((3, 3, 8, 8), complex)
    triple = np.empty((3, 3, 3, 8, 8), complex)
    epsilon = np.zeros((3, 3, 3))
    for k in range(3):
        epsilon[k, (k + 1) % 3, (k + 2) % 3] = 1
        epsilon[k, (k + 2) % 3, (k + 1) % 3] = -1
    for i, j in product(range(3), repeat=2):
        sigma23 = np.kron(pauli[i], pauli[j])
        pair[i, j] = np.kron(identity, sigma23)
        for k in range(3):
            triple[k, i, j] = np.kron(pauli[k], sigma23)
    return pair, triple, epsilon


@lru_cache(None)
def _spin_kernel(t_bra, t_ket, a, b):
    """A spin matrix for each Cartesian component of q2_i q2_m q3_j q3_n."""
    pair, triple, epsilon = _pauli_operators()
    bra_iso = coupled_spins(a, t_bra, 1, 1)
    ket_iso = coupled_spins(b, t_ket, 1, 1)
    iso_dot = bra_iso @ np.einsum("iist->st", pair) @ ket_iso
    iso_cross = bra_iso @ np.einsum("kij,kijst->st", epsilon, triple) @ ket_iso
    kernel = 4 * iso_dot * np.einsum("ijst,mn->imjnst", pair, np.eye(3))
    kernel -= iso_cross * np.einsum("kijst,kmn->imjnst", triple, epsilon)
    # Both q2 factors commute with each other, as do both q3 factors.
    kernel = (kernel + kernel.swapaxes(0, 1)) / 2
    kernel = (kernel + kernel.swapaxes(2, 3)) / 2
    return kernel.reshape(81, 8, 8)


@lru_cache(None)
def _pairings(labels):
    """Group Eq. (6.4) pairings that give the same product of covariances."""
    if not labels:
        return {(): 1}
    grouped = Counter()
    first, rest = labels[0], labels[1:]
    for partner, count in Counter(rest).items():
        # A trace of either solid-harmonic tensor is identically zero.
        if partner == first and first < 4:
            continue
        position = rest.index(partner)
        for subpairs, multiplicity in _pairings(rest[:position] + rest[position + 1 :]).items():
            pairs = tuple(sorted(((first, partner),) + subpairs))
            grouped[pairs] += count * multiplicity
    return dict(grouped)


@lru_cache(None)
def _contractions(degrees):
    """Cartesian axes identified by the Kronecker deltas of one representative pairing."""
    slots = tuple(v for v, degree in enumerate(degrees) for _ in range(degree))
    offsets = np.cumsum((0,) + degrees[:-1])
    result = []
    for pairs, multiplicity in _pairings(slots).items():
        labels = [0] * len(slots)
        position = offsets.copy()
        for index, (u, v) in enumerate(pairs):
            for vector in (u, v):
                labels[position[vector]] = index
                position[vector] += 1
        result.append((pairs, labels, multiplicity))
    return result


def _factor_polynomial(terms):
    """Extract shared covariances before evaluating the polynomial on a radial block."""
    if not terms:
        return 0.0
    if not terms[0][0]:
        return terms[0][1]
    counts = Counter(pair for pairs, _ in terms for pair in set(pairs))
    factor = max(counts, key=counts.get)
    quotient, remainder = [], []
    for pairs, coefficient in terms:
        if factor in pairs:
            position = pairs.index(factor)
            quotient.append((pairs[:position] + pairs[position + 1 :], coefficient))
        else:
            remainder.append((pairs, coefficient))
    return factor, _factor_polynomial(quotient), _factor_polynomial(remainder)


@lru_cache(None)
def _moment_polynomial(bra, ket, a, b):
    left = _spin_tensor(bra, a).conj()
    right = _spin_tensor(ket, b)
    kernel = _spin_kernel(bra[-1], ket[-1], a, b)
    # Cartesian slots are k'_a, K'_a, k_b, K_b, q2, q3 in that order.
    degrees = bra[:2] + ket[:2] + (2, 2)
    n_left, n_right, n_axes = sum(bra[:2]), sum(ket[:2]), sum(degrees)
    # All supplied channels fit a single precomputed tensor. Larger orbital
    # spaces contract only the diagonals selected by a given Wick pairing.
    if n_axes <= 12:
        tensor = (left @ kernel @ right.T).transpose(1, 2, 0).reshape((3,) * n_axes)
    else:
        left = left.reshape((3,) * n_left + (8,))
        right = right.reshape((3,) * n_right + (8,))
        kernel = kernel.reshape((3,) * 4 + (8, 8))
    result = []
    for pairs, axes, multiplicity in _contractions(degrees):
        if n_axes <= 12:
            value = np.einsum(tensor, axes, [])
        else:
            spin_bra, spin_ket = len(pairs), len(pairs) + 1
            value = np.einsum(
                left,
                axes[:n_left] + [spin_bra],
                right,
                axes[n_left:-4] + [spin_ket],
                kernel,
                axes[-4:] + [spin_bra, spin_ket],
                [],
                optimize="greedy",
            )
        value *= multiplicity
        if abs(value.imag) > 1e-11 * max(1.0, abs(value.real)):
            raise ArithmeticError("imaginary FM Gaussian moment in the real GEM basis")
        if abs(value.real) > 2e-14:
            result.append((pairs, float(value.real)))
    return _factor_polynomial(result)


def _evaluate(poly, cov):
    if isinstance(poly, float):
        return poly
    (i, j), quotient, remainder = poly
    return cov[..., i, j] * _evaluate(quotient, cov) + _evaluate(remainder, cov)


def angular_moment(bra, ket, a, b, covariance):
    """Normalized Gaussian moment of Eq. (6.3) including both Y_lm products.

    a,b are zero-based bra and ket spectator indices. covariance[...,i,j] is
    the covariance of one Cartesian component of (k'_a,K'_a,k_b,K_b,q2,q3).
    No radial/Fourier normalization, Gaussian determinant, strength, or cyclic
    multiplicity is included. The isoscalar result holds for both mirror nuclei.
    """
    covariance = np.asarray(covariance)
    if covariance.shape[-2:] != (6, 6):
        raise ValueError("FM angular moment requires a (..., 6, 6) covariance")

    def labels(ch):
        return ch.ell, ch.L, ch.I, ch.s, ch.two_S, ch.t

    poly = _moment_polynomial(labels(bra), labels(ket), a, b)
    if isinstance(poly, float):
        return np.full(covariance.shape[:-2], poly)
    return _evaluate(poly, covariance)
