"""Antisymmetric three-nucleon GEM basis, J=1/2+, T=1/2, Tz=+/-1/2."""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import factorial, pi, sqrt
from pathlib import Path

import numpy as np
from scipy.special import gamma
from sympy import Rational
from sympy.physics.wigner import clebsch_gordan

DATA = Path(__file__).resolve().parents[1] / "data"
# (r_c,R_c) in the pair-23 integration frame. Spectators are 1,2,3.
JACOBI = ((1, 0, 0, 1), (-0.5, 1, -0.75, -0.5), (-0.5, -1, 0.75, -0.5))
TWO_TZ = {"3He": -1, "3H": 1}  # 2*Tz = neutron count - proton count
PROJECTIONS = tuple(product((1, -1), repeat=3))  # twice m; isospin order (n, p)
ZERO = (0,) * 6


@dataclass(frozen=True)
class Channel:
    ell: int
    L: int
    I: int
    s: int
    two_S: int
    nr: int
    rmin: float
    rmax: float
    nR: int
    Rmin: float
    Rmax: float

    @property
    def t(self):
        return 1 - (self.ell + self.s) % 2

    def widths(self):
        r = np.geomspace(self.rmin, self.rmax, self.nr)
        R = np.geomspace(self.Rmin, self.Rmax, self.nR)
        return np.repeat(r, self.nR), np.tile(R, self.nr)


def read_channels(path=DATA / "channels.dat"):
    lines = Path(path).read_text().splitlines()
    count = int(lines[0][3:5])
    rows = []
    for line in lines[2 : 2 + count]:
        no, ell, L, I, s, S, nr, lo, hi, nR, Lo, Hi = line.split()
        two_S = 2 * Fraction(S)
        c = Channel(
            int(ell),
            int(L),
            int(I),
            int(s),
            int(two_S),
            int(nr),
            float(lo),
            float(hi),
            int(nR),
            float(Lo),
            float(Hi),
        )
        if (
            int(no) != len(rows) + 1
            or two_S.denominator != 1
            or c.s not in (0, 1)
            or c.two_S not in (1, 3)
            or min(c.ell, c.L) < 0
            or (c.ell + c.L) % 2
            or not abs(c.ell - c.L) <= c.I <= c.ell + c.L
            or not abs(2 * c.s - 1) <= c.two_S <= 2 * c.s + 1
            or not abs(2 * c.I - c.two_S) <= 1 <= 2 * c.I + c.two_S
            or not np.all(np.isfinite([c.rmin, c.rmax, c.Rmin, c.Rmax]))
            or min(c.nr, c.nR) < 1
            or not 0 < c.rmin <= c.rmax
            or not 0 < c.Rmin <= c.Rmax
        ):
            raise ValueError(f"Invalid channel {no}: {line}")
        rows.append(c)
    if len(rows) != count or not rows:
        raise ValueError("Incomplete first channel block")
    return rows


@lru_cache(None)
def cg(j1, m1, j2, m2, j, m):
    """Condon–Shortley coefficient with all six arguments doubled."""
    if m1 + m2 != m or abs(m1) > j1 or abs(m2) > j2 or abs(m) > j:
        return 0.0
    return float(clebsch_gordan(*(Rational(k, 2) for k in (j1, j2, j, m1, m2, m))))


@lru_cache(None)
def coupled_spins(c, pair, total, projection):
    """[(j,k)pair,i]total expanded in the eight ordered product states."""
    j, k = (c + 1) % 3, (c + 2) % 3
    return np.array(
        [
            cg(1, m[j], 1, m[k], 2 * pair, m[j] + m[k])
            * cg(2 * pair, m[j] + m[k], 1, m[c], total, projection)
            for m in PROJECTIONS
        ]
    )


def multiply(p, q):
    result = {}
    for a, u in p.items():
        for b, v in q.items():
            key = tuple(i + j for i, j in zip(a, b))
            result[key] = result.get(key, 0) + u * v
    return result


def power(poly, n):
    result = {ZERO: 1}
    for _ in range(n):
        result = multiply(result, poly)
    return result


def add_scaled(dest, source, scale):
    for key, val in source.items():
        dest[key] = dest.get(key, 0) + scale * val


@lru_cache(None)
def solid(ell, m, g, d):
    """Cartesian polynomial |u|^ell Y_ell,m(u), u = g*r + d*R."""
    if m < 0:
        return {k: (-1) ** (-m) * v.conjugate() for k, v in solid(ell, -m, g, d).items()}
    axes = []
    for axis in range(3):
        poly = {}
        for variable, coeff in ((axis, g), (axis + 3, d)):
            if coeff:
                key = list(ZERO)
                key[variable] = 1
                poly[tuple(key)] = coeff
        axes.append(poly)
    xy = axes[0].copy()
    add_scaled(xy, axes[1], 1j)
    radius2 = {}
    for axis in axes:
        add_scaled(radius2, multiply(axis, axis), 1)
    legendre = {}
    scale = (-1) ** m * sqrt((2 * ell + 1) * factorial(ell - m) / (4 * pi * factorial(ell + m)))
    for h in range((ell - m) // 2 + 1):
        coeff = (
            (-1) ** h
            * factorial(2 * ell - 2 * h)
            / (2**ell * factorial(h) * factorial(ell - h) * factorial(ell - 2 * h - m))
        )
        term = multiply(power(axes[2], ell - 2 * h - m), power(radius2, h))
        add_scaled(legendre, term, scale * coeff)
    return multiply(legendre, power(xy, m))


@lru_cache(None)
def spin_orbital(channel, c):
    """Monomial -> array indexed by M=(+1/2,-1/2) and the three spin labels."""
    g, d, a, b = JACOBI[c]
    result = {}
    for m in range(-channel.ell, channel.ell + 1):
        for n in range(-channel.L, channel.L + 1):
            mI = m + n
            orbital = cg(2 * channel.ell, 2 * m, 2 * channel.L, 2 * n, 2 * channel.I, 2 * mI)
            if not orbital:
                continue
            weights = []
            for two_M in (1, -1):
                mS = two_M - 2 * mI
                weight = cg(channel.two_S, mS, 2 * channel.I, 2 * mI, 1, two_M)
                weights.append(weight * coupled_spins(c, channel.s, channel.two_S, mS))
            term = multiply(solid(channel.ell, m, g, d), solid(channel.L, n, a, b))
            add_scaled(result, term, orbital * np.array(weights))
    return result


def radial_norm(ell, nu):
    return np.sqrt(2 * (2 * nu) ** (ell + 1.5) / gamma(ell + 1.5))


def amplitudes(channels, coefficients, positions, two_M=1, two_Tz=TWO_TZ["3H"]):
    """Psi at (3,3) positions in fm. Result indices are spin then isospin (8 x 8)."""
    positions = np.asarray(positions, dtype=float)
    if positions.shape != (3, 3) or two_M not in (1, -1):
        raise ValueError("Expected three 3-vectors and two_M = +/-1")
    if two_Tz not in (-1, 1):
        raise ValueError("two_Tz must be +1 (3H) or -1 (3He)")
    if np.shape(coefficients) != (sum(ch.nr * ch.nR for ch in channels),):
        raise ValueError("Coefficient vector does not match channel widths")
    r = positions[2] - positions[1]
    R = positions[0] - (positions[1] + positions[2]) / 2
    coordinates = np.r_[r, R]
    result = np.zeros((8, 8), complex)
    offset = 0
    for ch in channels:
        widths, long_widths = ch.widths()
        nu, lam = 1 / widths**2, 1 / long_widths**2
        weights = (
            coefficients[offset : offset + len(nu)]
            * radial_norm(ch.ell, nu)
            * radial_norm(ch.L, lam)
        )
        offset += len(nu)
        for c, (g, d, a, b) in enumerate(JACOBI):
            rc, Rc = g * r + d * R, a * r + b * R
            radial = weights @ np.exp(-nu * (rc @ rc) - lam * (Rc @ Rc))
            spin = sum(
                np.prod(coordinates**key) * v[(1 - two_M) // 2]
                for key, v in spin_orbital(ch, c).items()
            )
            iso = coupled_spins(c, ch.t, 1, two_Tz)
            result += radial * np.outer(spin, iso)
    return result / sqrt(3)
