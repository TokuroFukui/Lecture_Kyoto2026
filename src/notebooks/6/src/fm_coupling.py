"""Pion-vertex coupling choices and a triton ground-state fit of the Delta cutoff."""

from functools import lru_cache
from math import pi, sqrt

import numpy as np
from scipy.optimize import brentq

from fm_threebody import FMParameters
from obep_kernel import MASS, exchange_terms


def fm_parameters(
    model, mode, *, delta_mass=1232.0, cutoff_n=None, cutoff_delta=None, f_delta=None
):
    """Construct the monopole vertices; static FM depends on the square of each coupling."""
    _, m_pi, g2_over_4pi, pion_cutoff, _, _ = next(
        term for term in exchange_terms(0, model) if term[0] == "pi"
    )
    f_nn = sqrt(4 * pi * g2_over_4pi) * m_pi / (2 * MASS)
    if f_delta is not None and mode != "fixed":
        raise ValueError("--f-pi-n-delta applies to --fm fixed")
    if mode == "empirical":
        f_delta = sqrt(4 * pi * 0.35)  # Machleidt (1989), Table B.1
    elif mode == "large-nc":
        f_delta = 3 * f_nn / sqrt(2)  # Table 1 of Strohmeier & Kaiser (2020)
    elif mode == "fixed":
        if f_delta is None or not np.isfinite(f_delta):
            raise ValueError("fixed FM coupling requires a finite --f-pi-n-delta")
    else:
        raise ValueError("expected FM coupling mode empirical, large-nc or fixed")
    if cutoff_n is None:
        cutoff_n = pion_cutoff
    return FMParameters(
        pion_mass_mev=m_pi,
        delta_gap_mev=delta_mass - MASS,
        cutoff_n_mev=cutoff_n,
        cutoff_delta_mev=cutoff_n if cutoff_delta is None else cutoff_delta,
        f_pi_nn=f_nn,
        f_pi_n_delta=f_delta,
    )


def fit_delta_cutoff(parameters, binding_at, target_binding, bracket=None):
    """Fit Lambda_Delta in MeV using the lowest 3H energy for each trial.

    binding_at(cutoff) is -E0 for the user's fixed basis, 2NF, Lambda_N
    and couplings. An explicit positive bracket selects a crossing. By default
    search above the pion mass, trying progressively harder cutoffs if needed.
    """
    if not np.isfinite(target_binding) or target_binding <= 0:
        raise ValueError("target binding must be finite and positive (MeV)")
    pion = parameters.pion_mass_mev
    if parameters.f_pi_n_delta == 0 or parameters.f_pi_nn == 0 or parameters.cutoff_n_mev == pion:
        raise ValueError("the FM force vanishes for these inputs; Lambda_Delta is unidentifiable")

    if bracket is None:
        upper = max(parameters.cutoff_n_mev, 2 * pion)
        bounds = (pion, upper, 2 * upper, 4 * upper)
    else:
        bounds = np.asarray(bracket, dtype=float)
        if bounds.shape != (2,) or not np.all(np.isfinite(bounds)) or not 0 < bounds[0] < bounds[1]:
            raise ValueError("the Lambda_Delta bracket requires two finite positive cutoffs, LO < HI")

    @lru_cache(maxsize=None)
    def residual(cutoff):
        binding = float(binding_at(cutoff))
        if not np.isfinite(binding):
            raise ValueError(f"nonfinite 3H binding at Lambda_Delta={cutoff:g} MeV")
        return binding - target_binding

    lo = bounds[0]
    f_lo = residual(lo)
    for hi in bounds[1:]:
        if abs(f_lo) <= 1e-10:
            return float(lo)
        f_hi = residual(hi)
        if abs(f_hi) <= 1e-10:
            return float(hi)
        if np.signbit(f_hi) != np.signbit(f_lo):
            return float(brentq(residual, lo, hi, xtol=1e-8))
        lo, f_lo = hi, f_hi
    raise ValueError(
        f"no bracketed 3H ground-state fit for B={target_binding:g} MeV in the sampled "
        f"Lambda_Delta interval [{bounds[0]:g}, {bounds[-1]:g}] MeV; "
        "choose an interval whose endpoint bindings straddle the target"
    )
