"""Read partial-wave or operator contacts into the Appendix C convention."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Mapping

import numpy as np

from physconst import hc
from normalization import LEGACY_TO_APPENDIX_C_PARTIAL_WAVE, NOC2_TO_NOC1


EXPECTED_SCHEMA_VERSION = 1
EXPECTED_SOURCE_MOMENTUM_MEASURE = "d^3p/(2*pi)^3"
FIT_NORMALIZATION = {
    "basis": "partial_wave",
    "state_normalization": "NOC2",
    "momentum_measure": EXPECTED_SOURCE_MOMENTUM_MEASURE,
    "partial_wave_projection": "MEC2",
    "central_projection": "F_l(p', p) = (1/2) integral_-1^1 dx P_l(x) f(p', p, x), x = cos(theta)",
}
LO_UNIT = "1e4 GeV^-2"
NLO_UNIT = "1e4 GeV^-4"
LO_UNIT_TO_MEV_FM3 = hc**3 * 1.0e-2
NLO_UNIT_TO_MEV_FM5 = hc**5 * 1.0e-8
CHANNELS = ("1S0", "3S1")
JSON_LEC_KEYS = ("C1S0", "C3S1")
P_CHANNELS = ("1P1", "3P0", "3P1", "3P2")
P_JSON_LEC_KEYS = tuple("C" + channel for channel in P_CHANNELS)
SD_JSON_LEC_KEY = "C3S1_3D1"
CONTACT_NAMES = ('C0_1S0', 'C2_1S0', 'C0_3S1', 'C2_3S1', 'C_SD',
              'C_1P1', 'C_3P0', 'C_3P1', 'C_3P2')


OPERATOR_NAMES = ("C_S", "C_T", "C1", "C2", "C3", "C4", "C5", "C6", "C7")

# Rows correspond to 1S0, 3P0, 1P1, 3P1, 3S1, 3S1-3D1 and 3P2.
# The S-D sign includes the manuscript's i^(-l) basis phase.
OPERATOR_NLO_TO_MEC1 = 4 * np.pi * np.array([
    [   1, 1/4,   -3, -3/4,    0,               -1,             -1/4],
    [-2/3, 1/6, -2/3,  1/6, -2/3,                2,             -1/2],
    [-2/3, 1/6,    2, -1/2,    0,              2/3,             -1/6],
    [-2/3, 1/6, -2/3,  1/6, -1/3,             -4/3,              1/3],
    [   1, 1/4,    1,  1/4,    0,              1/3,             1/12],
    [   0,   0,    0,    0,    0, -2*np.sqrt(2)/3,    -np.sqrt(2)/6],
    [-2/3, 1/6, -2/3,  1/6,  1/3,                0,                0],
])


@dataclass(frozen=True)
class PartialWaveLECSet:
    """Partial-wave LECs in NOC1/MEC1 units; None means not supplied."""

    interaction: str
    lo_couplings_mev_fm3: tuple[float, float]
    nlo_couplings_mev_fm5: tuple[float, float]
    source_path: Path | None
    p_couplings_mev_fm5: tuple[float, float, float, float] | None = None
    sd_coupling_mev_fm5: float | None = None

    def require_complete_nlo(self) -> None:
        """Reject unavailable contacts instead of assuming zero scattering."""
        if self.p_couplings_mev_fm5 is None or self.sd_coupling_mev_fm5 is None:
            raise ValueError(
                "full NLO scattering requires C1P1, C3P0, C3P1, C3P2 and "
                "C3S1_3D1; supply fitted LECs (explicit zeros are allowed)"
            )


def _mapping(value: object, field: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a JSON object")
    return value


def _finite_channel_values(
    values: Mapping[str, object],
    field: str,
) -> tuple[float, float]:
    missing = [key for key in JSON_LEC_KEYS if key not in values]
    if missing:
        raise ValueError(f"{field} is missing channels: {missing}")

    result = tuple(float(values[key]) for key in JSON_LEC_KEYS)
    if not all(math.isfinite(value) for value in result):
        raise ValueError(f"{field} must contain finite values")
    return result


def _operator_values(values, names):
    """Read by name; accept C_S/CS and C1/C_1 spellings, without ambiguous duplicates."""
    result = []
    for name in names:
        suffix = name.replace("_", "")[1:]
        matches = [key for key in ("C" + suffix, "C_" + suffix) if key in values]
        if len(matches) != 1:
            raise ValueError(f"expected exactly one value for operator contact {name}")
        value = float(values[matches[0]])
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        result.append(value)
    return np.asarray(result)


def project_operator_lecs(values, *, interaction="User-supplied LECs", source_path=None):
    """Project a flat mapping of NOC1 operator LECs in MeV fm³ (LO) and MeV fm⁵ (NLO)."""
    lo = _operator_values(values, OPERATOR_NAMES[:2])
    ci = _operator_values(values, OPERATOR_NAMES[2:])
    return _project_to_mec1(lo, ci, interaction, source_path)


def _project_to_mec1(lo, ci, interaction, source_path):
    cs, ct = lo
    s0, p0, p_singlet, p1, s1, sd, p2 = OPERATOR_NLO_TO_MEC1 @ ci
    return PartialWaveLECSet(
        interaction=interaction, source_path=source_path,
        lo_couplings_mev_fm3=(4 * np.pi * (cs - 3 * ct), 4 * np.pi * (cs + ct)),
        nlo_couplings_mev_fm5=(s0, s1), sd_coupling_mev_fm5=sd,
        p_couplings_mev_fm5=(p_singlet, p0, p1, p2),
    )


def operator_lecs_from_partial_waves(lecs: PartialWaveLECSet) -> dict[str, float]:
    """Recover C_S, C_T and C1 through C7 from a full NLO fit in solver units."""
    lecs.require_complete_nlo()
    singlet, triplet = lecs.lo_couplings_mev_fm3
    cs = (singlet + 3 * triplet) / (16 * np.pi)
    ct = (triplet - singlet) / (16 * np.pi)

    # Match the row order used in the forward partial-wave projection.
    s0, s1 = lecs.nlo_couplings_mev_fm5
    p_singlet, p0, p1, p2 = lecs.p_couplings_mev_fm5
    partial_waves = [s0, p0, p_singlet, p1, s1, lecs.sd_coupling_mev_fm5, p2]
    ci = np.linalg.solve(OPERATOR_NLO_TO_MEC1, partial_waves)
    return dict(zip(OPERATOR_NAMES, (cs, ct, *ci)))


def _operator_unit_scale(unit, physical_unit, eft_unit, eft_scale):
    if unit == physical_unit:
        return 1.
    if unit == eft_unit:
        return eft_scale
    raise ValueError(f"expected operator unit {physical_unit!r} or {eft_unit!r}, got {unit!r}")


def operator_lecs_from_payload(payload, source_path):
    """Read a schema-1 operator-basis JSON and return projected solver contacts."""
    name = _schema_interaction(payload)
    norm = _mapping(payload.get("normalization"), "normalization")
    if norm.get("basis") not in ("operator", "nonpw"):
        raise ValueError("lec_mode='nonpw' requires normalization.basis='operator' or 'nonpw'")
    measures = {"d^3p": ("NOC1", 1.), EXPECTED_SOURCE_MOMENTUM_MEASURE: ("NOC2", NOC2_TO_NOC1)}
    measure = norm.get("momentum_measure")
    if measure not in measures:
        raise ValueError(f"unknown operator momentum measure: {measure!r}")
    state, factor = measures[measure]
    if norm.get("state_normalization", state) != state:
        raise ValueError("state_normalization disagrees with momentum_measure")
    lecs = _mapping(payload.get("lecs"), "lecs")
    lo = _mapping(lecs.get("lo"), "lecs.lo")
    nlo = _mapping(lecs.get("nlo"), "lecs.nlo")
    cs_ct = _operator_values(_mapping(lo.get("values"), "lecs.lo.values"), OPERATOR_NAMES[:2])
    ci = _operator_values(_mapping(nlo.get("values"), "lecs.nlo.values"), OPERATOR_NAMES[2:])
    lo_scale = _operator_unit_scale(lo.get("unit"), "MeV fm^3", LO_UNIT, LO_UNIT_TO_MEV_FM3)
    nlo_scale = _operator_unit_scale(nlo.get("unit"), "MeV fm^5", NLO_UNIT, NLO_UNIT_TO_MEV_FM5)
    return _project_to_mec1(cs_ct * (lo_scale * factor), ci * (nlo_scale * factor), name, source_path)


def _kernel_factor(payload: Mapping[str, object]) -> float:
    normalization = _mapping(payload.get("normalization"), "normalization")
    if normalization.get("basis") != "partial_wave":
        raise ValueError("normalization.basis must be 'partial_wave'")
    if normalization.get("momentum_measure") != EXPECTED_SOURCE_MOMENTUM_MEASURE:
        raise ValueError(f"normalization.momentum_measure must be {EXPECTED_SOURCE_MOMENTUM_MEASURE!r}")
    if normalization.get("state_normalization", "NOC2") != "NOC2":
        raise ValueError("normalization.state_normalization must agree with the NOC2 momentum measure")

    # Schema 1 files without a projection used the old LSPI radial convention.
    projection = normalization.get("partial_wave_projection", "MEC2")
    if projection == "4*pi convention used by skyrme2lec":
        # Early LSPI fits copied this LECSK label while exporting MEC2 values.
        # Genuine skyrme2lec exports already include the MEC1 angular factor.
        fit = payload.get("fit")
        is_lspi_fit = ("source" not in payload and isinstance(fit, Mapping)
                       and {"regulator", "observables", "optimization"}.issubset(fit))
        projection = "MEC2" if is_lspi_fit else "MEC1"
    if projection == "MEC1":
        return NOC2_TO_NOC1
    if projection == "MEC2":
        return LEGACY_TO_APPENDIX_C_PARTIAL_WAVE
    raise ValueError(f"unsupported normalization.partial_wave_projection: {projection!r}")


def load_partial_wave_lecs_json(
    path: str | Path, *, require_full_nlo: bool = False
) -> PartialWaveLECSet:
    """Read LSPI or LECSK contacts, including available P and S-D contacts.

    Old S-wave-only files remain usable by the old S-wave API. Full-channel
    calculations must supply every contact, even when its value is zero.
    """

    source_path = Path(path).expanduser().resolve()
    with source_path.open("r", encoding="utf-8") as stream:
        payload = _mapping(json.load(stream), "root")

    return partial_wave_lecs_from_payload(payload, source_path, require_full_nlo=require_full_nlo)


def _schema_interaction(payload):
    if payload.get("schema_version") != EXPECTED_SCHEMA_VERSION:
        raise ValueError(
            "unsupported LEC JSON schema_version: "
            f"{payload.get('schema_version')!r}; expected {EXPECTED_SCHEMA_VERSION}"
        )

    interaction = payload.get("interaction")
    if not isinstance(interaction, str) or not interaction.strip():
        raise ValueError("interaction must be a non-empty string")
    return interaction


def partial_wave_lecs_from_payload(payload, source_path, *, require_full_nlo=False):
    """Convert an already-read schema-1 document using its stated normalization."""
    interaction = _schema_interaction(payload)
    kernel_factor = _kernel_factor(payload)

    lecs = _mapping(payload.get("lecs"), "lecs")
    lo = _mapping(lecs.get("lo"), "lecs.lo")
    nlo = _mapping(lecs.get("nlo"), "lecs.nlo")
    if lo.get("unit") != LO_UNIT:
        raise ValueError(f"lecs.lo.unit must be {LO_UNIT!r}")
    if nlo.get("unit") != NLO_UNIT:
        raise ValueError(f"lecs.nlo.unit must be {NLO_UNIT!r}")

    lo_raw = _finite_channel_values(
        _mapping(lo.get("values"), "lecs.lo.values"),
        "lecs.lo.values",
    )
    nlo_raw = _finite_channel_values(
        _mapping(nlo.get("values"), "lecs.nlo.values"),
        "lecs.nlo.values",
    )

    lo_conversion = LO_UNIT_TO_MEV_FM3 * kernel_factor
    nlo_conversion = NLO_UNIT_TO_MEV_FM5 * kernel_factor
    nlo_values = _mapping(nlo.get("values"), "lecs.nlo.values")
    extra_values = {}
    for key in (*P_JSON_LEC_KEYS, SD_JSON_LEC_KEY):
        if key in nlo_values:
            value = float(nlo_values[key])
            if not math.isfinite(value):
                raise ValueError(f"lecs.nlo.values.{key} must be finite")
            extra_values[key] = value * nlo_conversion

    result = PartialWaveLECSet(
        interaction=interaction,
        lo_couplings_mev_fm3=tuple(
            value * lo_conversion for value in lo_raw
        ),
        nlo_couplings_mev_fm5=tuple(
            value * nlo_conversion for value in nlo_raw
        ),
        source_path=source_path,
        p_couplings_mev_fm5=(
            tuple(extra_values[key] for key in P_JSON_LEC_KEYS)
            if all(key in extra_values for key in P_JSON_LEC_KEYS) else None
        ),
        sd_coupling_mev_fm5=extra_values.get(SD_JSON_LEC_KEY),
    )
    if require_full_nlo:
        result.require_complete_nlo()
    return result
