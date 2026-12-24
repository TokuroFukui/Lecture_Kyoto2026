"""Pionless NLO pair kernels in the GEM radial measure p^2 dp (p in fm^-1)."""

from dataclasses import dataclass
import json
from math import pi
from pathlib import Path

import numpy as np

DEFAULT_LECS = Path(__file__).resolve().parents[1] / "data" / "lecs_PWA93_NLO.json"
HBARC = 197.3269601  # MeV fm, same constant as the LSPI export
NORMALIZATION = 1 / (2 * pi**2)
S_WAVES = {"C1S0": (0, 0, 1), "C3S1": (1, 1, 0)}
P_WAVES = {"C1P1": (0, 1, 0), "C3P0": (1, 0, 1), "C3P1": (1, 1, 1), "C3P2": (1, 2, 1)}
SD = "C3S1_3D1"


@dataclass(frozen=True)
class PairPotential:
    cutoff: float
    exponent: float
    lo: dict
    nlo: dict

    def __post_init__(self):
        for value in (self.cutoff, self.exponent):
            if not np.isfinite(value) or value <= 0:
                raise ValueError("cutoff and exponent must be finite and positive")

    def regulator(self, p):
        p = np.asarray(p, dtype=float)
        if np.any(p < 0) or not np.isfinite(p).all():
            raise ValueError("radial momenta must be finite and nonnegative")
        with np.errstate(over="ignore"):
            return np.exp(-((p / self.cutoff) ** self.exponent))

    def terms(self):
        """Yield (sjt, (l',power'), (l,power), GEM coupling), including both orientations."""
        for key, sjt in S_WAVES.items():
            yield sjt, (0, 0), (0, 0), self.lo[key]
            yield sjt, (0, 2), (0, 0), self.nlo[key]
            yield sjt, (0, 0), (0, 2), self.nlo[key]
        for key, sjt in P_WAVES.items():
            yield sjt, (1, 1), (1, 1), self.nlo[key]
        yield (1, 1, 0), (2, 2), (0, 0), self.nlo[SD]
        yield (1, 1, 0), (0, 0), (2, 2), self.nlo[SD]

    def kernel(self, lprime, l, s, j, t, pprime, p):
        """Broadcastable pprime (bra), p (ket); output in MeV fm^3."""
        pp, p = np.broadcast_arrays(np.asarray(pprime, float), np.asarray(p, float))
        regulators = self.regulator(pp) * self.regulator(p)
        value = np.zeros_like(pp)
        for sjt, (lp, vp), (lk, vk), coupling in self.terms():
            if (s, j, t) == sjt and (lprime, l) == (lp, lk):
                value += coupling * pp**vp * p**vk
        return value * regulators


def load_potential(path=DEFAULT_LECS, cutoff=None, exponent=None):
    with Path(path).open(encoding="utf-8") as stream:
        data = json.load(stream)
    norm = data["normalization"]
    if (
        norm["basis"],
        norm["state_normalization"],
        norm["momentum_measure"],
        norm["partial_wave_projection"],
    ) != ("partial_wave", "NOC2", "d^3p/(2*pi)^3", "MEC2"):
        raise ValueError("expected LSPI NOC2/MEC2 partial-wave LECs")
    reg = data["regulator"] if "regulator" in data else data["fit"]["regulator"]
    if reg["kind"] != "exponential":
        raise ValueError("expected an exponential regulator")

    def converted(order, unit, factor, names):
        block = data["lecs"][order]
        if block["unit"] != unit:
            raise ValueError(f"unsupported {order} unit: {block['unit']}")
        result = {key: float(block["values"][key]) * factor * NORMALIZATION for key in names}
        if not all(np.isfinite(v) for v in result.values()):
            raise ValueError("nonfinite LEC")
        return result

    return PairPotential(
        float(reg["cutoff_fm_inverse"] if cutoff is None else cutoff),
        float(reg["exponent"] if exponent is None else exponent),
        converted("lo", "1e4 GeV^-2", 1e-2 * HBARC**3, S_WAVES),
        converted("nlo", "1e4 GeV^-4", 1e-8 * HBARC**5, (*S_WAVES, *P_WAVES, SD)),
    )
