"""Momentum-space regulators shared by the S-wave interactions."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt


class ExponentialRegulator:
    r"""Return ``exp(-(p / cutoff)**exponent)`` and its derivative.

    Momentum and ``cutoff_fm_inverse`` are expressed in fm^-1.  The
    exponent must be at least one so that the derivative used by the
    principal-value loop integration is finite at the origin.
    """

    def __init__(
        self,
        cutoff_fm_inverse: float,
        exponent: float,
    ) -> None:
        if not math.isfinite(cutoff_fm_inverse) or cutoff_fm_inverse <= 0.0:
            raise ValueError("cutoff_fm_inverse must be finite and positive")
        if not math.isfinite(exponent) or exponent < 1.0:
            raise ValueError("exponent must be finite and at least one")

        self.cutoff_fm_inverse = float(cutoff_fm_inverse)
        self.exponent = float(exponent)

    @staticmethod
    def _return_shape(
        value: np.ndarray,
        argument: npt.ArrayLike,
    ) -> float | np.ndarray:
        if np.asarray(argument).ndim == 0:
            return float(value)
        return np.asarray(value)

    def __call__(self, p: npt.ArrayLike) -> float | np.ndarray:
        """Evaluate the regulator at momentum magnitude ``p``."""
        momentum = np.asarray(p, dtype=float)
        if np.any(momentum < 0.0):
            raise ValueError("momentum magnitude must be non-negative")

        ratio = momentum / self.cutoff_fm_inverse
        value = np.exp(-(ratio**self.exponent))
        return self._return_shape(value, p)

    def derivative(self, p: npt.ArrayLike) -> float | np.ndarray:
        """Evaluate the derivative with respect to ``p``."""
        momentum = np.asarray(p, dtype=float)
        if np.any(momentum < 0.0):
            raise ValueError("momentum magnitude must be non-negative")

        ratio = momentum / self.cutoff_fm_inverse
        value = (
            -self.exponent
            / self.cutoff_fm_inverse
            * ratio ** (self.exponent - 1.0)
            * np.exp(-(ratio**self.exponent))
        )
        return self._return_shape(value, p)


class SharpRegulator:
    r"""Exact step u(p)=1 for 0 <= p < Lambda, zero for p >= Lambda.

    The boundary value is chosen as zero. It does not define a scattering
    calculation at k=Lambda, where the loop has an endpoint singularity.
    derivative() is the ordinary derivative away from the jump only;
    sharp loops must use their finite integration domain explicitly.
    """
    kind = "sharp"
    exponent = None

    def __init__(self, cutoff_fm_inverse):
        if not math.isfinite(cutoff_fm_inverse) or cutoff_fm_inverse <= 0:
            raise ValueError("cutoff_fm_inverse must be finite and positive")
        self.cutoff_fm_inverse = float(cutoff_fm_inverse)

    def __call__(self, p):
        momentum = np.asarray(p, dtype=float)
        if np.any(~np.isfinite(momentum)) or np.any(momentum < 0):
            raise ValueError("momentum magnitude must be finite and non-negative")
        return ExponentialRegulator._return_shape(
            np.asarray(momentum < self.cutoff_fm_inverse, dtype=float), p)

    def derivative(self, p):
        self(p)
        momentum = np.asarray(p, dtype=float)
        if np.any(momentum == self.cutoff_fm_inverse):
            raise ValueError("sharp regulator derivative is undefined at p=Lambda")
        return ExponentialRegulator._return_shape(np.zeros_like(momentum), p)


def make_regulator(cutoff, exponent=2., kind="exponential"):
    """Build a full-NLO regulator; exponent is unused for an exact sharp step."""
    if kind == "sharp":
        return SharpRegulator(cutoff)
    if kind != "exponential":
        raise ValueError("regulator_kind must be exponential or sharp")
    if exponent is None or not np.isfinite(exponent) or exponent < 2 or exponent % 2:
        raise ValueError("Appendix-C regulator exponent must be an even integer >= 2")
    return ExponentialRegulator(cutoff, exponent)


def regulator_metadata(cutoff, exponent=2., kind="exponential"):
    regulator = make_regulator(cutoff, exponent, kind)
    return dict(kind=kind, cutoff_fm_inverse=regulator.cutoff_fm_inverse,
                exponent=regulator.exponent)


def regulator_label(cutoff, exponent=2., kind="exponential"):
    settings = regulator_metadata(cutoff, exponent, kind)
    return (f"sharp cutoff, Lambda={cutoff:g} fm^-1" if kind == "sharp" else
            f"exponential, Lambda={cutoff:g} fm^-1, n={settings['exponent']:g}")
