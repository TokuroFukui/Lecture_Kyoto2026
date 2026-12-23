"""Uncoupled np 1S0 threshold matching.

k cot(delta) = -1/a + (r/2) k^2 + O(k^4).
The common nonlocal exponential and sharp regulators admit analytic threshold moments.
We match the k->0 coefficients exactly, then verify with the full LS solver.
These scalar formulas must not be applied to a coupled triplet T_SS entry.
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.special import gamma

from partial_waves import NLOPartialWaveSolver, S_FACTOR
from physconst import hc, muac
from regulators import make_regulator


@dataclass(frozen=True)
class SingletTarget:
    scattering_length_fm: float = -23.740
    effective_range_fm: float = 2.77
    scattering_length_error_fm: float = 0.020
    effective_range_error_fm: float = 0.05
    particle_pair: str = 'np'
    partial_wave: str = '1S0'
    source: str = 'Machleidt and Slaus, J. Phys. G 27 (2001) R69, Sec. 2.2'
    source_url: str = 'https://doi.org/10.1088/0954-3899/27/5/201'
    open_source_url: str = 'https://arxiv.org/pdf/nucl-th/0101056'

    def __post_init__(self):
        values = (self.scattering_length_fm, self.effective_range_fm,
                  self.scattering_length_error_fm, self.effective_range_error_fm)
        if not np.all(np.isfinite(values)) or self.scattering_length_fm == 0:
            raise ValueError('target parameters must be finite, with nonzero scattering length')
        if min(values[2:]) < 0:
            raise ValueError('target uncertainties must be non-negative')
        if (self.particle_pair, self.partial_wave) != ('np', '1S0'):
            raise ValueError('this empirical target is explicitly for np 1S0')


NP_SINGLET = SingletTarget()


class NoRealThresholdSolution(ValueError):
    """The iterated real C0+C2 potential cannot match these threshold inputs."""


def threshold_moments(cutoff, exponent=2., *, regulator_kind="exponential"):
    """I0(0), I1(0), I2(0), d Re I0/d(k^2)|0, d(u^-2)/d(k^2)|0.

    All loops include 1/(hbar*c)^2, like partial_waves._loop_moments.
    d Re I0/d(k^2) = (2 mu/hc^2) integral (1-u(q)^2)/q^2 dq.
    """
    make_regulator(cutoff, exponent, regulator_kind)
    if regulator_kind == "sharp":
        prefactor = 2*muac/hc**2
        return (*[-prefactor*cutoff**(2*j+1)/(2*j+1) for j in range(3)],
                prefactor/cutoff, 0.)
    if not np.isfinite(exponent) or exponent < 2 or exponent % 2:
        raise ValueError('exponent must be an even integer >= 2')
    n, cutoff = float(exponent), float(cutoff)
    prefactor = 2*muac/hc**2
    moments = [-prefactor*cutoff**(2*j+1)/n*2**(-(2*j+1)/n)*gamma((2*j+1)/n)
               for j in range(3)]
    derivative = prefactor*2**(1/n)/cutoff*gamma(1-1/n)
    external = 2/cutoff**2 if n == 2 else 0.
    return (*moments, derivative, external)


def c0_at_scattering_length(c2, scattering_length, cutoff, exponent=2., *, regulator_kind="exponential"):
    """Return c0 for a given c2 and target scattering length in fm."""
    if not np.isfinite(scattering_length) or scattering_length == 0 or not np.isfinite(c2):
        raise ValueError('finite C2 and finite nonzero scattering length are required')
    i0, i1, i2, _, _ = threshold_moments(cutoff, exponent, regulator_kind=regulator_kind)
    denominator = i0 + S_FACTOR / scattering_length
    if denominator == 0:
        raise NoRealThresholdSolution('singular scattering-length matching denominator')
    return (1-c2*i1)**2/denominator-c2*c2*i2


def threshold_parameters(c0, c2, cutoff, exponent=2., *, regulator_kind="exponential"):
    """Exact a, r predicted by the fitted uncoupled S potential, in fm.

    F(k^2) = k*cot(delta) = -Re[1/T(k)]/S_FACTOR.
    a = -1/F(0), r = 2*dF/d(k^2)|0.
    Evaluate these coefficients analytically using threshold_moments;
    there is no finite-window regression and no empirical target input.
    """
    values = s_wave_threshold(c0, c2, cutoff, exponent, regulator_kind=regulator_kind)
    if values["effective_range_fm"] is None:
        raise ValueError('vanishing threshold numerator is not covered by this expansion')
    return values


def s_wave_threshold(c0, c2, cutoff, exponent=2., *, sd_coupling=0., regulator_kind="exponential"):
    """Exact threshold expansion of the S-dominated eigenphase.

    The S-D off-diagonal on-shell T is O(k²), so diagonalizing changes
    its nonzero S eigenvalue first at O(k⁴). Internal D loops enter both
    the constant and k² coefficients of the on-shell S kernel below.
    Set sd_coupling=0 for the uncoupled singlet.
    """
    if not np.all(np.isfinite([c0, c2, sd_coupling])):
        raise ValueError('LECs must be finite')
    i0, i1, i2, derivative, external = threshold_moments(cutoff, exponent, regulator_kind=regulator_kind)
    b2 = (1-c2*i1)**2
    d2 = sd_coupling**2
    n0 = c0+(c2*c2+d2)*i2
    n2 = 2*c2-(c2*c2-d2)*i1
    if n0 == 0:
        if b2 == 0:
            raise ValueError('singular zero-energy kernel: threshold coefficients are indeterminate')
        # A zero scattering length gives a pole in k*cot(delta).
        return dict(scattering_length_fm=0., effective_range_fm=None,
                    intercept_fm_inverse=None, slope_fm=None)
    inverse_t0 = b2/n0-i0
    intercept = -inverse_t0/S_FACTOR
    slope = (-external*inverse_t0+b2*n2/n0**2+derivative)/S_FACTOR
    return dict(scattering_length_fm=float(-1/intercept) if intercept != 0 else float('inf'),
                effective_range_fm=float(2*slope), intercept_fm_inverse=float(intercept),
                slope_fm=float(slope))


def match_singlet(cutoff=1.3, exponent=2., target=NP_SINGLET, *, regulator_kind="exponential"):
    """Match a and r exactly, retaining both real on-shell equivalent branches.

    Let B=1+C2*A0, A0=-I1(0), alpha=(C0+C2^2 I2(0))/B^2,
    beta=(2 C2+C2^2 A0)/B^2. Then T^-1=u^-2[(alpha+beta*k^2)^-1-I0].
    The intercept fixes alpha; the slope fixes beta. Real finite LECs require
    1-A0*beta=1/B^2 > 0. This is a restriction of the iterated potential.
    """
    i0, i1, _, derivative, external = threshold_moments(cutoff, exponent, regulator_kind=regulator_kind)
    a, r = target.scattering_length_fm, target.effective_range_fm
    denominator = i0+S_FACTOR/a
    if denominator == 0:
        raise NoRealThresholdSolution('singular threshold matching denominator')
    alpha, a0 = 1/denominator, -i1
    beta = S_FACTOR*alpha**2*(r/2+external/a-derivative/S_FACTOR)
    margin = 1-a0*beta
    max_range = 2*(derivative/S_FACTOR-external/a+1/(S_FACTOR*alpha**2*a0))
    if margin <= 0:
        raise NoRealThresholdSolution(
            f'Lambda={cutoff:g}, regulator={regulator_kind}: no finite real C0,C2 for r={r:g} fm; '
            f'this model requires r < {max_range:.8g} fm at a={a:g} fm')
    branches = []
    for sign in (1., -1.):
        b = sign/np.sqrt(margin)
        c2 = (b-1)/a0
        c0 = c0_at_scattering_length(c2, a, cutoff, exponent, regulator_kind=regulator_kind)
        branches.append(dict(C0_1S0=float(c0), C2_1S0=float(c2), B_sign=int(sign),
                             **threshold_parameters(c0, c2, cutoff, exponent, regulator_kind=regulator_kind)))
    chosen = min(branches, key=lambda p: np.linalg.norm([p['C0_1S0']/80, p['C2_1S0']/20]))
    return dict(**chosen, method='effective_range', success=True, target=asdict(target),
                cutoff_fm_inverse=float(cutoff), exponent=None if regulator_kind == "sharp" else float(exponent),
                regulator_kind=regulator_kind,
                real_solution_margin=float(margin), maximum_effective_range_fm=float(max_range),
                branches=branches,
                selection='smaller norm of (C0/80, C2/20); branches give identical on-shell scattering',
                matching='exact k->0 intercept and slope; no phase-shift residual in this sector')


def kcot_from_lecs(momenta, c0, c2, cutoff=1.3, exponent=2., *, regulator_kind="exponential"):
    """Evaluate k cot(delta) with the primary LS solver, including k=0."""
    k = np.asarray(momenta, dtype=float)
    if k.ndim != 1 or np.any(~np.isfinite(k)) or np.any(k < 0):
        raise ValueError('momenta must be a finite non-negative one-dimensional array')
    solver = NLOPartialWaveSolver([c0, 0.], [c2, 0.], np.zeros(4), 0., cutoff, exponent, regulator_kind=regulator_kind)
    if regulator_kind == "sharp" and np.any(k >= cutoff):
        raise ValueError("k cot(delta) requires k < Lambda for a sharp regulator")
    t = np.array([solver.tmat(float(q))[0][0] for q in k])
    if np.any(np.abs(t) == 0):
        raise ValueError('k cot(delta) has a pole at a zero of T')
    return -(1/t).real/S_FACTOR


def fit_effective_range_line(momenta, kcot, *, fixed_intercept=None):
    """Ordinary least squares in k^2 over an explicitly supplied window.

    This finite-window diagnostic does not replace the exact matching and
    does not turn PWA table samples into independent experimental data.
    """
    k, y = np.asarray(momenta, dtype=float), np.asarray(kcot, dtype=float)
    if k.ndim != 1 or y.shape != k.shape or len(k) < 2:
        raise ValueError('at least two matching momentum and kcot values are required')
    if np.any(~np.isfinite(k)) or np.any(k < 0) or np.any(~np.isfinite(y)) or len(np.unique(k)) < 2:
        raise ValueError('finite values and at least two distinct non-negative momenta are required')
    x = k*k
    if fixed_intercept is None:
        intercept, slope = np.linalg.lstsq(np.column_stack((np.ones(len(k)), x)), y, rcond=None)[0]
    else:
        intercept = float(fixed_intercept)
        if not np.isfinite(intercept):
            raise ValueError('fixed intercept must be finite')
        slope = np.dot(x, y-intercept)/np.dot(x, x)
    return dict(intercept_fm_inverse=float(intercept), slope_fm=float(slope),
                scattering_length_fm=float(-1/intercept) if intercept else float('inf'),
                effective_range_fm=float(2*slope), points=len(k),
                k_min_fm_inverse=float(k.min()), k_max_fm_inverse=float(k.max()),
                rms_kcot_fm_inverse=float(np.sqrt(np.mean((y-intercept-slope*x)**2))),
                fixed_intercept=fixed_intercept is not None)


def empirical_line(momenta, target=NP_SINGLET):
    """Central ERE line and propagated one-sigma band assuming cov(a,r)=0.

    The band includes only quoted empirical input errors, not EFT truncation
    error or the finite-window bias of an ERE straight line.
    """
    x = np.asarray(momenta, dtype=float)**2
    a, r = target.scattering_length_fm, target.effective_range_fm
    central = -1/a+r*x/2
    sigma = np.sqrt((target.scattering_length_error_fm/a**2)**2+
                    (x*target.effective_range_error_fm/2)**2)
    return central, sigma
