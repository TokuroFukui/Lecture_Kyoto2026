"""Full NLO pionless-EFT scattering, EFT-DFT v7 Appendix C.

The regularized V^(0)+V^(2) is iterated nonperturbatively. Momenta are
wave numbers (fm^-1), C0 is in MeV fm^3, and all two-derivative contacts
are in MeV fm^5, in the NOC1/MEC1 convention with radial measure dp p^2.
Bansal's S-wave-only fit is deliberately not used to supply P/S-D LECs.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

import integ_green
from lec_json import PartialWaveLECSet, P_CHANNELS
from physconst import hc, muac
from regulators import make_regulator

UNCOUPLED_CHANNELS = ("1S0", *P_CHANNELS)
COUPLED_CHANNELS = ("3S1", "3D1")
OBSERVABLES = (*UNCOUPLED_CHANNELS, "bar_delta_S", "bar_delta_D", "bar_epsilon_1")
S_FACTOR = np.pi * muac / hc**2


def _momentum(k: float) -> float:
    value = float(k)
    if not np.isfinite(value) or value < 0.0:
        raise ValueError("momentum must be finite and non-negative (fm^-1)")
    return value


def _finite_array(values, size: int, name: str) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if result.shape != (size,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain {size} finite real values")
    return result.copy()


class _Quadratic:
    def __init__(self, regulator):
        self.regulator = regulator

    def __call__(self, p):
        return p * p * self.regulator(p)

    def derivative(self, p):
        return 2.0 * p * self.regulator(p) + p * p * self.regulator.derivative(p)


@lru_cache(maxsize=8192)
def _loop_moments(k: float, cutoff: float, exponent: float = 2., regulator_kind="exponential") -> tuple[complex, ...]:
    """I0, I1, I2; reuse the three integrals across LEC sets and channels."""
    regulator = make_regulator(cutoff, exponent, regulator_kind)
    quadratic = _Quadratic(regulator)
    matrix = integ_green.loop_integral_matrix(
        k, muac, (regulator, quadratic),
        (regulator.derivative, quadratic.derivative),
        upper_limit=cutoff if regulator_kind == "sharp" else np.inf,
    ) / hc**2
    return matrix[0, 0], matrix[0, 1], matrix[1, 1]


def _solve(coupling: np.ndarray, loop: np.ndarray) -> np.ndarray:
    # Solve directly because the S-D coupling matrix is singular.
    return np.linalg.solve(np.eye(len(coupling)) - coupling @ loop, coupling)


class NLOPartialWaveSolver:
    """Five uncoupled channels and the coupled (S,D) sector.

    Use a common exponential or exact sharp regulator. P-wave
    contacts are ordered (1P1, 3P0, 3P1, 3P2); S-wave pairs (1S0, 3S1).
    The supplied S-D contact keeps the sign of C3S1_3D1.
    It multiplies p_D^2, with rows = outgoing and columns = incoming.
    All contacts are mandatory: zero is a deliberate input, not a fit.
    """

    def __init__(
        self,
        lo_couplings_mev_fm3,
        nlo_couplings_mev_fm5,
        p_couplings_mev_fm5,
        sd_coupling_mev_fm5: float,
        cutoff_fm_inverse: float,
        exponent: float = 2.0,
        *, regulator_kind: str = "exponential",
    ) -> None:
        c0 = _finite_array(lo_couplings_mev_fm3, 2, "S-wave C0")
        c2 = _finite_array(nlo_couplings_mev_fm5, 2, "S-wave C2")
        self._p_couplings = _finite_array(p_couplings_mev_fm5, 4, "P-wave contacts")
        csd = float(sd_coupling_mev_fm5)
        if not np.isfinite(csd):
            raise ValueError("S-D contact must be finite")
        self.regulator_kind = regulator_kind
        self.regulator = make_regulator(cutoff_fm_inverse, exponent, regulator_kind)
        self._singlet_coupling = np.array([[c0[0], c2[0]], [c2[0], 0.0]])
        self._sd_coupling = np.array([
            [c0[1], c2[1], csd], [c2[1], 0.0, 0.0], [csd, 0.0, 0.0]
        ])

    @classmethod
    def from_lecs(cls, lecs: PartialWaveLECSet, cutoff_fm_inverse: float,
                  exponent: float = 2.0, *, regulator_kind="exponential") -> NLOPartialWaveSolver:
        lecs.require_complete_nlo()
        return cls(
            lecs.lo_couplings_mev_fm3, lecs.nlo_couplings_mev_fm5,
            lecs.p_couplings_mev_fm5, lecs.sd_coupling_mev_fm5,
            cutoff_fm_inverse, exponent, regulator_kind=regulator_kind,
        )

    def _g_sd(self, p: float) -> np.ndarray:
        u = self.regulator(_momentum(p))
        return u * np.array([[1.0, p * p, 0.0], [0.0, 0.0, p * p]])

    def potential_sd(self, p_out: float, p_in: float) -> np.ndarray:
        """Return the off-shell 2x2 S-D potential for convention checks."""
        return self._g_sd(p_out) @ self._sd_coupling @ self._g_sd(p_in).T

    def tmat(self, k: float) -> tuple[np.ndarray, np.ndarray]:
        """Return five scalar on-shell T's and a 2x2 (S,D) T matrix."""
        k = _momentum(k)
        if self.regulator_kind == "sharp":
            if k == self.regulator.cutoff_fm_inverse:
                raise ValueError("k=Lambda is an endpoint singularity for a sharp cutoff")
            if k > self.regulator.cutoff_fm_inverse:
                return np.zeros(5, dtype=complex), np.zeros((2,2), dtype=complex)
        i0, i1, i2 = _loop_moments(
            k, self.regulator.cutoff_fm_inverse, self.regulator.exponent, self.regulator_kind
        )
        s_loop = np.array([[i0, i1], [i1, i2]])
        # The free propagator preserves l, so F13 = F23 = 0.
        sd_loop = np.array([[i0, i1, 0.0], [i1, i2, 0.0], [0.0, 0.0, i2]])
        u = self.regulator(k)
        g_s = u * np.array([1.0, k * k])
        uncoupled = np.empty(5, dtype=complex)
        uncoupled[0] = g_s @ _solve(self._singlet_coupling, s_loop) @ g_s
        uncoupled[1:] = (k * u)**2 * self._p_couplings / (
            1.0 - self._p_couplings * i1
        )
        g_sd = self._g_sd(k)
        coupled = g_sd @ _solve(self._sd_coupling, sd_loop) @ g_sd.T
        return uncoupled, coupled

    def smat(self, k: float) -> tuple[np.ndarray, np.ndarray]:
        """S = 1 - 2 pi i mu k T/(hbar*c)^2, in physical channels."""
        uncoupled, coupled = self.tmat(k)
        factor = 2.0j * S_FACTOR * k
        return 1.0 - factor * uncoupled, np.eye(2) - factor * coupled

    def scattering_lengths(self) -> np.ndarray:
        """Singlet and coupled-triplet threshold scattering lengths (fm)."""
        uncoupled, coupled = self.tmat(0.0)
        return S_FACTOR * np.array([uncoupled[0].real, coupled[0, 0].real])

    def scattering_volumes(self) -> np.ndarray:
        """Return P-wave scattering volumes in fm^3 in P_CHANNELS order."""
        i1 = _loop_moments(
            0.0, self.regulator.cutoff_fm_inverse, self.regulator.exponent, self.regulator_kind
        )[1].real
        return S_FACTOR * self._p_couplings / (1.0 - self._p_couplings * i1)


def stapp_smatrix(angles_radians) -> np.ndarray:
    """Reconstruct the S matrix from (..., 3) arrays of Stapp angles (S, D, epsilon)."""
    values = np.asarray(angles_radians, dtype=float)
    if values.ndim < 1 or values.shape[-1] != 3 or not np.all(np.isfinite(values)):
        raise ValueError("Stapp angles must be finite with last dimension 3")
    ds, dd, eps = np.moveaxis(values, -1, 0)
    result = np.empty(values.shape[:-1] + (2, 2), dtype=complex)
    result[..., 0, 0] = np.exp(2j * ds) * np.cos(2 * eps)
    result[..., 1, 1] = np.exp(2j * dd) * np.cos(2 * eps)
    result[..., 0, 1] = 1j * np.exp(1j * (ds + dd)) * np.sin(2 * eps)
    result[..., 1, 0] = result[..., 0, 1]
    return result


def _matrix_errors(matrices: np.ndarray) -> tuple[float, float]:
    adjoint = matrices.conj().swapaxes(-1, -2)
    unitary = float(np.max(np.abs(adjoint @ matrices - np.eye(2))))
    symmetric = float(np.max(np.abs(matrices - matrices.swapaxes(-1, -2))))
    return unitary, symmetric


def extract_stapp(s_matrices, *, initial_phases_radians=None,
                  tolerance: float = 1.0e-8) -> np.ndarray:
    """Extract Stapp angles, unwrapping the phases before computing epsilon.

    Input is (2,2) or (n,2,2) on an ordered, sufficiently fine energy grid.
    The first phases are chosen nearest initial_phases_radians=(S,D), if
    provided; otherwise they use principal branches. No deuteron bound
    state is assumed for arbitrary LECs. A pi shift of one phase changes
    epsilon's sign. The standard cos(2 epsilon)>=0 branch is returned.

    At an isolated zero of both diagonals, only the phase sum is fixed.
    Continue their difference from the preceding point (or an explicit
    initial reference). Such individual phases are not uniquely measurable.
    """
    values = np.asarray(s_matrices, dtype=complex)
    scalar = values.shape == (2, 2)
    matrices = values[None] if scalar else values
    if (matrices.ndim != 3 or matrices.shape[1:] != (2, 2)
            or len(matrices) == 0 or not np.all(np.isfinite(matrices))):
        raise ValueError("S must be a finite (2,2) matrix or non-empty (n,2,2) array")
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("tolerance must be finite and positive")
    unitary, symmetric = _matrix_errors(matrices)
    if max(unitary, symmetric) > tolerance:
        raise ValueError(f"S must be symmetric and unitary: errors {symmetric:g}, {unitary:g}")
    previous = (None if initial_phases_radians is None else
                _finite_array(initial_phases_radians, 2, "initial bar phases"))
    result = np.empty((len(matrices), 3))
    for index, matrix in enumerate(matrices):
        x = 0.5 * (abs(matrix[0, 0]) + abs(matrix[1, 1]))
        if x <= 1.0e-12:
            if previous is None:
                raise ValueError("vanishing Stapp diagonals need initial_phases_radians or a preceding point")
            phase_sum = np.angle(-1j * matrix[0, 1])
            phase_sum += np.pi * np.rint((previous.sum() - phase_sum) / np.pi)
            phases = previous + 0.5 * (phase_sum - previous.sum())
        else:
            phases = 0.5 * np.angle(np.diag(matrix))
            if previous is not None:
                phases += np.pi * np.rint((previous - phases) / np.pi)
        y_complex = -1j * np.exp(-1j * phases.sum()) * matrix[0, 1]
        if abs(y_complex.imag) > tolerance:
            raise ValueError("inconsistent Stapp off-diagonal phase")
        result[index, :2] = phases
        result[index, 2] = 0.5 * np.arctan2(y_complex.real, x)
        previous = phases
    if np.max(np.abs(stapp_smatrix(result) - matrices)) > 4 * tolerance:
        raise ValueError("Stapp parameters failed to reconstruct S")
    return result[0] if scalar else result


@dataclass(frozen=True)
class PhaseShiftResult:
    """All eight observables; column labels are OBSERVABLES."""

    momenta_fm_inverse: np.ndarray
    phase_shifts_deg: np.ndarray
    uncoupled_s: np.ndarray
    coupled_s: np.ndarray
    max_unitarity_error: float
    max_symmetry_error: float
    max_stapp_reconstruction_error: float

    def observable(self, name: str) -> np.ndarray:
        return self.phase_shifts_deg[:, OBSERVABLES.index(name)]


def phase_shifts(selected_solver: NLOPartialWaveSolver, momenta_fm_inverse,
                 *, initial_phases_radians=None) -> PhaseShiftResult:
    """Calculate five phases, two bar phases, and bar epsilon on a grid.

    Optional initial references have seven entries: the five uncoupled
    phases, then bar_delta_S and bar_delta_D. They choose integer-pi
    branches nearest the first sample, not bound-state counts. Starting
    sufficiently close to threshold is the caller's responsibility.
    """
    momenta = np.asarray(momenta_fm_inverse, dtype=float)
    if (momenta.ndim != 1 or momenta.size == 0
            or not np.all(np.isfinite(momenta)) or np.any(momenta < 0)
            or np.any(np.diff(momenta) <= 0)):
        raise ValueError("momenta must be a non-empty, finite, non-negative, strictly increasing grid")
    reference = (None if initial_phases_radians is None else
                 _finite_array(initial_phases_radians, 7, "initial phase references"))
    pairs = [selected_solver.smat(float(k)) for k in momenta]
    uncoupled = np.asarray([pair[0] for pair in pairs])
    coupled = np.asarray([pair[1] for pair in pairs])
    if not np.all(np.isfinite(uncoupled)):
        raise ValueError("non-finite uncoupled S matrix")
    error = float(np.max(np.abs(np.abs(uncoupled) - 1.0)))
    if error > 1e-8:
        raise ValueError(f"uncoupled S is not unitary: error {error:g}")
    phases = 0.5 * np.unwrap(np.angle(uncoupled), axis=0)
    if reference is not None:
        phases += np.pi * np.rint((reference[:5] - phases[0]) / np.pi)
    stapp = extract_stapp(coupled, initial_phases_radians=(
        None if reference is None else reference[5:]
    ))
    unitary, symmetric = _matrix_errors(coupled)
    return PhaseShiftResult(
        momenta.copy(), np.degrees(np.column_stack((phases, stapp))),
        uncoupled, coupled, max(error, unitary), symmetric,
        float(np.max(np.abs(stapp_smatrix(stapp) - coupled))),
    )


@dataclass(frozen=True)
class NLOCutoffScanResult:
    cutoffs_fm_inverse: np.ndarray
    momenta_fm_inverse: np.ndarray
    phase_shifts_deg: np.ndarray  # (cutoff, momentum, eight observables)
    scattering_lengths_fm: np.ndarray  # (cutoff, (1S0, coupled 3S1))
    scattering_volumes_fm3: np.ndarray  # (cutoff, P_CHANNELS)
    max_unitarity_errors: np.ndarray
    max_stapp_reconstruction_errors: np.ndarray
    regulator_kind: str = "exponential"
    exponent: float | None = 2.0


def run_cutoff_scan(lecs: PartialWaveLECSet, cutoffs_fm_inverse,
                    momenta_fm_inverse, exponent: float = 2.0,
                    *, initial_phases_radians=None, regulator_kind="exponential") -> NLOCutoffScanResult:
    """Fixed-LEC full NLO scan, common cutoff for all channels at each step."""
    lecs.require_complete_nlo()
    cutoffs = np.asarray(cutoffs_fm_inverse, dtype=float)
    if (cutoffs.ndim != 1 or cutoffs.size == 0
            or not np.all(np.isfinite(cutoffs)) or np.any(cutoffs <= 0)):
        raise ValueError("cutoffs must be a non-empty 1D array of finite positive values")
    results, lengths, volumes = [], [], []
    for cutoff in cutoffs:
        solver = NLOPartialWaveSolver.from_lecs(lecs, float(cutoff), exponent, regulator_kind=regulator_kind)
        results.append(phase_shifts(solver, momenta_fm_inverse,
                                   initial_phases_radians=initial_phases_radians))
        lengths.append(solver.scattering_lengths())
        volumes.append(solver.scattering_volumes())
    return NLOCutoffScanResult(
        cutoffs.copy(), results[0].momenta_fm_inverse,
        np.asarray([r.phase_shifts_deg for r in results]),
        np.asarray(lengths), np.asarray(volumes),
        np.asarray([r.max_unitarity_error for r in results]),
        np.asarray([r.max_stapp_reconstruction_error for r in results]),
        regulator_kind, solver.regulator.exponent,
    )
