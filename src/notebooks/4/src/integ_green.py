"""Free Green-function loop integrals for separable S-wave contacts."""

from collections.abc import Callable, Sequence

import numpy as np
from scipy.integrate import quad

from physconst import pi


def loop_integral_matrix(
    k: float,
    mu: float,
    form_factors: Sequence[Callable[[float], float]],
    form_factor_derivatives: Sequence[Callable[[float], float]],
    epsabs: float = 1.0e-10,
    epsrel: float = 1.0e-10,
    *, upper_limit: float = np.inf,
) -> np.ndarray:
    r"""Evaluate the loop matrix for a separable interaction.

    The returned elements use the NOC1/MEC1 partial-wave convention.

        F_ij(E) = integral_0^infinity dp p^2
                  u_i(p) u_j(p)/(E-p^2/(2 mu)+i0).

    Here ``p`` and ``k`` are wave numbers in fm^-1 and ``mu`` is in MeV.
    The result has not yet been divided by ``(hbar*c)^2``.
    For a sharp cutoff, pass upper_limit=Lambda and factors valid inside
    [0,Lambda). The finite-interval PV subtraction restores the logarithmic
    boundary term; merely truncating the subtracted integral is incorrect.
    """
    if np.isnan(upper_limit) or upper_limit <= 0:
        raise ValueError("upper_limit must be positive or infinity")
    if np.isfinite(upper_limit) and k == upper_limit:
        raise ValueError("k=Lambda is an endpoint singularity for a sharp cutoff")
    if not np.isfinite(k) or k < 0.0:
        raise ValueError("k must be non-negative")
    if not np.isfinite(mu) or mu <= 0.0:
        raise ValueError("mu must be positive")
    if not form_factors:
        raise ValueError("at least one form factor is required")
    if len(form_factors) != len(form_factor_derivatives):
        raise ValueError(
            "form_factors and form_factor_derivatives must have equal length"
        )

    values_at_k = np.asarray(
        [form_factor(k) for form_factor in form_factors],
        dtype=float,
    )
    derivatives_at_k = np.asarray(
        [derivative(k) for derivative in form_factor_derivatives],
        dtype=float,
    )
    number_of_factors = len(form_factors)
    result = np.empty(
        (number_of_factors, number_of_factors),
        dtype=complex,
    )

    for row in range(number_of_factors):
        for column in range(row, number_of_factors):
            value_at_k = values_at_k[row] * values_at_k[column]

            def regularized_integrand(p: float) -> float:
                values_at_p = np.asarray(
                    [form_factor(p) for form_factor in form_factors],
                    dtype=float,
                )
                product_at_p = values_at_p[row] * values_at_p[column]

                if k == 0.0:
                    return -product_at_p

                scale = max(1.0, k)
                if abs(p - k) < 1.0e-8 * scale:
                    # Limit of [p^2 u_i(p)u_j(p)-k^2 u_i(k)u_j(k)]
                    # divided by (k^2-p^2) as p approaches k.
                    product_derivative_at_k = (
                        derivatives_at_k[row] * values_at_k[column]
                        + values_at_k[row] * derivatives_at_k[column]
                    )
                    return (
                        -value_at_k
                        - 0.5 * k * product_derivative_at_k
                    )

                return (
                    p * p * product_at_p - k * k * value_at_k
                ) / (k * k - p * p)

            if k == 0.0 or k > upper_limit:
                real_integral = quad(regularized_integrand, 0., upper_limit,
                                     epsabs=epsabs, epsrel=epsrel, limit=300)[0]
            else:
                real_integral = (
                    quad(regularized_integrand, 0., k,
                         epsabs=epsabs, epsrel=epsrel, limit=300)[0]
                    + quad(regularized_integrand, k, upper_limit,
                           epsabs=epsabs, epsrel=epsrel, limit=300)[0])
            # PV int_0^Lambda dp/(k^2-p^2)
            # = log| (Lambda+k)/(Lambda-k) |/(2k).
            # This is zero only when the upper endpoint is infinity.
            if np.isfinite(upper_limit) and k > 0.:
                smaller, larger = min(k, upper_limit), max(k, upper_limit)
                log_ratio = np.log1p(2*smaller/(larger-smaller))
                real_integral += .5*k*value_at_k*log_ratio
            real_part = 2.0*mu*real_integral
            imag_part = -pi*mu*k*value_at_k if k < upper_limit else 0.
            matrix_element = real_part + 1.0j * imag_part
            result[row, column] = matrix_element
            result[column, row] = matrix_element

    return result
