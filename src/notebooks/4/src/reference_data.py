"""Reference data used by the S-wave benchmark notebook."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from physconst import hc, m_n, m_p


CHANNELS = ("1S0", "3S1")

# Empirical neutron-proton values quoted in Table IV of
# Piarulli et al., Phys. Rev. C 94, 054007 (2016).
EMPIRICAL_NP_SCATTERING_LENGTHS_FM = np.asarray((-23.740, 5.419))
EMPIRICAL_NP_SCATTERING_LENGTH_UNCERTAINTIES_FM = np.asarray((0.020, 0.007))


@dataclass(frozen=True)
class PhaseShiftTable:
    """One NN-OnLine phase-shift table on a momentum grid."""

    lab_energies_mev: np.ndarray
    momenta_mev_c: np.ndarray
    phase_shifts_deg: np.ndarray
    source_path: Path


def neutron_proton_cm_momentum_mev_c(lab_energies_mev: np.ndarray) -> np.ndarray:
    """Convert neutron laboratory kinetic energy to exact np c.m. momentum."""

    kinetic_energies = np.asarray(lab_energies_mev, dtype=float)
    if np.any(~np.isfinite(kinetic_energies)) or np.any(kinetic_energies < 0.0):
        raise ValueError("laboratory energies must be finite and non-negative")

    mandelstam_s = (m_n + m_p) ** 2 + 2.0 * m_p * kinetic_energies
    return m_p * np.sqrt(
        kinetic_energies * (kinetic_energies + 2.0 * m_n) / mandelstam_s
    )


def print_fit_scales(max_lab_energy_mev, cutoffs_fm_inverse):
    """Notebook summary at the configured upper fit energy for stationary-target np."""
    p_max = float(neutron_proton_cm_momentum_mev_c(max_lab_energy_mev))
    k_max = p_max / hc
    pion_mass_mev = 140.0
    print(f"T_lab^(max) = {max_lab_energy_mev:g} MeV (fit), "
          f"p_max = {p_max:.3f} MeV/c, k_max = {k_max:.5f} fm^-1")
    print(f"p_max/(m_pi c) = {p_max/pion_mass_mev:.5f}  (m_pi c^2 = {pion_mass_mev:g} MeV)")
    print("Lambda [fm^-1]   k_max/Lambda")
    for cutoff in np.atleast_1d(cutoffs_fm_inverse):
        print(f"{cutoff:14.3f}   {k_max/cutoff:.5f}")


def neutron_lab_kinetic_energy_mev(momenta_mev_c: np.ndarray) -> np.ndarray:
    """Invert the exact np c.m. momentum conversion for a stationary proton."""
    p = np.asarray(momenta_mev_c, dtype=float)
    if np.any(~np.isfinite(p)) or np.any(p < 0):
        raise ValueError("c.m. momenta must be finite and non-negative")
    cm_total_energy = np.hypot(p, m_n) + np.hypot(p, m_p)
    lab_momentum = p * (cm_total_energy / m_p)
    # Rationalize E_n - m_n to retain precision at threshold (c = 1).
    return lab_momentum * (lab_momentum / (np.hypot(lab_momentum, m_n) + m_n))


def load_nn_online_phase_table(path: str | Path) -> PhaseShiftTable:
    """Load whitespace-separated ``T_lab [MeV], delta [deg]`` rows.

    Non-numeric header and comment lines are ignored, so the numerical table
    copied from NN-OnLine can be used without adding a special header format.
    """

    source_path = Path(path).expanduser().resolve()
    rows: list[tuple[float, float]] = []
    for line in source_path.read_text(encoding="utf-8").splitlines():
        fields = line.replace("D", "E").replace(",", " ").split()
        if len(fields) < 2:
            continue
        try:
            lab_energy, phase_shift = float(fields[0]), float(fields[1])
        except ValueError:
            continue
        if np.isfinite(lab_energy) and np.isfinite(phase_shift):
            rows.append((lab_energy, phase_shift))

    if not rows:
        raise ValueError(
            f"no numeric T_lab/phase-shift rows were found in {source_path}"
        )

    values = np.asarray(rows, dtype=float)
    if np.any(values[:, 0] < 0.0):
        raise ValueError("PWA93 laboratory energies must be non-negative")
    order = np.argsort(values[:, 0])
    values = values[order]
    return PhaseShiftTable(
        lab_energies_mev=values[:, 0],
        momenta_mev_c=neutron_proton_cm_momentum_mev_c(values[:, 0]),
        phase_shifts_deg=values[:, 1],
        source_path=source_path,
    )
