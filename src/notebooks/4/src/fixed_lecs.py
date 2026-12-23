"""Predict all eight np angles and both S-wave threshold parameters with fixed LECs."""

import argparse
from collections.abc import Mapping
import csv
import json
from pathlib import Path

import numpy as np

from effective_range import s_wave_threshold
from fit_pwa93 import FILENAMES as PWA93_FILENAMES
from full_nlo_scan import EXTENDED_LAB_ENERGY_MEV, LABELS, save_scan, scan_phase_grid
from lec_json import (
    CONTACT_NAMES, OPERATOR_NAMES, PartialWaveLECSet, operator_lecs_from_payload,
    partial_wave_lecs_from_payload, project_operator_lecs,
)
from partial_waves import OBSERVABLES
from physconst import hc
from project_paths import PROJECT_ROOT, PWA93_DIRECTORY
from reference_data import load_nn_online_phase_table, neutron_proton_cm_momentum_mev_c
from regulators import make_regulator


def _pwa93_points(directory, column, max_momentum):
    """Read the positive-energy reference points in the plotted momentum range."""
    table = load_nn_online_phase_table(Path(directory) / PWA93_FILENAMES[column])
    keep = (table.momenta_mev_c > 0) & (table.momenta_mev_c <= max_momentum)
    return table.momenta_mev_c[keep], table.phase_shifts_deg[keep]


def internal_lecs(*, C0_1S0, C2_1S0, C0_3S1, C2_3S1, C_SD, C_1P1, C_3P0, C_3P1, C_3P2):
    """NOC1/MEC1 solver units: C0 in MeV fm³ and derivative contacts in MeV fm⁵."""
    return PartialWaveLECSet(
        interaction="User-supplied LECs", source_path=None,
        lo_couplings_mev_fm3=(C0_1S0, C0_3S1), nlo_couplings_mev_fm5=(C2_1S0, C2_3S1),
        sd_coupling_mev_fm5=C_SD, p_couplings_mev_fm5=(C_1P1, C_3P0, C_3P1, C_3P2),
    )


def predict(lecs, output_directory, *, lec_mode="pw", cutoff=None, regulator=None, exponent=None,
            max_lab_energy_mev=EXTENDED_LAB_ENERGY_MEV, points=201,
            initial_phases_deg=None, save_plot=True, pwa93_directory=PWA93_DIRECTORY):
    """Compute from a JSON path, named manual contacts, or a projected PartialWaveLECSet.

    Explicit settings override the input fit metadata. For external LECs the
    defaults are an exponential regulator, Lambda=1.3 fm^-1 and n=2.
    PWA93 points are used only for plotting. Set pwa93_directory=None to omit them.
    Return the phase scan, the two threshold rows and the written paths.
    """
    fit = {}
    if lec_mode not in ("pw", "nonpw"):
        raise ValueError("lec_mode must be 'pw' or 'nonpw'")
    if isinstance(lecs, Mapping):
        lecs = internal_lecs(**lecs) if lec_mode == "pw" else project_operator_lecs(lecs)
    elif isinstance(lecs, PartialWaveLECSet):
        if lec_mode != "pw":
            raise ValueError("a PartialWaveLECSet is already projected; use lec_mode='pw'")
    else:
        path = Path(lecs).expanduser().resolve()
        payload = json.loads(path.read_text(encoding="utf-8"))
        if lec_mode == "pw":
            lecs = partial_wave_lecs_from_payload(payload, path, require_full_nlo=True)
        else:
            lecs = operator_lecs_from_payload(payload, path)
        fit = payload.get("fit", {})
    settings = fit.get("regulator", {})
    kind = settings.get("kind", "exponential") if regulator is None else regulator
    cutoff = settings.get("cutoff_fm_inverse", 1.3) if cutoff is None else cutoff
    if exponent is None:
        exponent = settings.get("exponent") if kind == settings.get("kind", "exponential") else None
        exponent = 2. if exponent is None else exponent
    reg = make_regulator(cutoff, exponent, kind)
    if initial_phases_deg is None and fit.get("convention", "").startswith("Nuclear bar (Stapp)"):
        initial_phases_deg = [0, 0, 0, 0, 0, 180, 0]
    initial = None if initial_phases_deg is None else np.radians(initial_phases_deg)
    if not np.isfinite(max_lab_energy_mev) or max_lab_energy_mev <= 0:
        raise ValueError("max_lab_energy_mev must be positive and finite")
    if not isinstance(points, (int, np.integer)) or points < 2:
        raise ValueError("points must be an integer >= 2")
    p_max = float(neutron_proton_cm_momentum_mev_c(max_lab_energy_mev))
    grid = np.linspace(0., p_max / hc, points)
    scan = scan_phase_grid(lecs, cutoff, grid, exponent, kind, initial)

    rows = []
    for j, channel in enumerate(("1S0", "3S1")):
        values = s_wave_threshold(lecs.lo_couplings_mev_fm3[j], lecs.nlo_couplings_mev_fm5[j],
                                  cutoff, exponent, regulator_kind=kind,
                                  sd_coupling=0. if j == 0 else lecs.sd_coupling_mev_fm5)
        rows.append(dict(channel=channel, regulator=kind, cutoff_fm_inverse=cutoff,
                         exponent=reg.exponent, scattering_length_fm=values["scattering_length_fm"],
                         effective_range_fm=values["effective_range_fm"]))
    # Match the momentum axis and energy range of the fixed-LEC prediction.
    reference = None
    if save_plot and pwa93_directory is not None:
        reference = [_pwa93_points(pwa93_directory, j, p_max) for j in range(len(OBSERVABLES))]

    directory = Path(output_directory)
    paths = save_scan(scan, lecs, directory / "phase_shifts", initial_phases_radians=initial,
                      save_plot=save_plot, fit_max_lab_energy_mev=fit.get("max_lab_energy_mev"),
                      reference=reference)
    thresholds_path = directory / "threshold_parameters.csv"
    with thresholds_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return scan, rows, (*paths, thresholds_path)


def compare_p_waves(cases, fixed_scan, output_path, *, by_case=False, pwa93_directory=PWA93_DIRECTORY):
    """Compare operator LEC sets without refitting. Group by channel or by interaction."""
    import matplotlib.pyplot as plt

    triplet = ("3P0", "3P1", "3P2")
    channels = triplet if by_case else (*triplet, "1P1")
    if not cases:
        raise ValueError("Supply at least one interaction.")

    # Use the same momentum grid for all interactions.
    grid = fixed_scan.momenta_fm_inverse
    columns = [OBSERVABLES.index(name) for name in channels]
    phases = {}
    for case, lecs in cases.items():
        scan = scan_phase_grid(project_operator_lecs(lecs), fixed_scan.cutoffs_fm_inverse[0],
                               grid, fixed_scan.exponent, fixed_scan.regulator_kind,
                               np.radians([0, 0, 0, 0, 0, 180, 0]))
        phases[case] = scan.phase_shifts_deg[0][:, columns]

    momenta = grid * hc
    reference = [_pwa93_points(pwa93_directory, j, momenta[-1]) for j in columns]
    styles = ("-", "--", "-.", ":")
    # Exercise 2 adds one panel per interaction. Exercise 1 keeps one per channel.
    panels = len(cases) if by_case else len(channels)
    ncols = min(2, panels)
    nrows = (panels + 1) // 2
    figsize = (5.5 if panels == 1 else 10, 4 + 2.5 * (nrows - 1))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize,
                             sharex=True, sharey=by_case, squeeze=False, layout="constrained")
    if panels < axes.size:
        axes[-1, -1].remove()
    if by_case:
        # Show the three triplet phases on the same scale for each interaction.
        for axis, (case, angles) in zip(axes.flat, phases.items()):
            axis.set_title(case)
            for j, marker in enumerate(("o", "^", "s")):
                label = LABELS[columns[j]]
                axis.plot(momenta, angles[:, j], styles[j], color=f"C{j}", lw=2, label=label)
                axis.plot(*reference[j], marker, color=f"C{j}", ms=3.5, mfc="none",
                          mew=0.8, alpha=0.55, zorder=1, label="PWA93 " + label)
    else:
        # Each panel compares all LS strengths in one channel.
        for j, axis in enumerate(axes.flat):
            axis.set_title(LABELS[columns[j]], fontsize=14)
            for i, (strength, angles) in enumerate(phases.items()):
                axis.plot(momenta, angles[:, j], styles[i % len(styles)], lw=2,
                          label=rf"$\lambda_{{\rm LS}}={strength:g}$")
            axis.plot(*reference[j], "o", ms=3.5, mfc="none", mec="black", mew=0.8, label="PWA93 np")
    for axis in fig.axes:
        axis.grid(alpha=0.22)
        axis.set_xlim(0, momenta[-1])
    # Label the lowest occupied panel in each column, even with three panels.
    for axis in fig.axes[-ncols:]:
        axis.tick_params(labelbottom=True)
        axis.set_xlabel(r"$p_{\rm rel}$ [MeV/$c$]")
    fig.supylabel("Phase shift [deg]")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3 if by_case else min(6, len(labels)),
               frameon=False)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def print_thresholds(rows):
    print(f"regulator = {rows[0]['regulator']}, Lambda = {rows[0]['cutoff_fm_inverse']:g} fm^-1"
          + (f", n = {rows[0]['exponent']:g}" if rows[0]['exponent'] is not None else ""))
    print("channel       a [fm]        r [fm]")
    for row in rows:
        r = row["effective_range_fm"]
        r_text = "undefined (a=0)" if r is None else f"{r:.7f}"
        print(f"{row['channel']:7s} {row['scattering_length_fm']:12.7f}  {r_text:>12s}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--lecs", type=Path, help="schema-1 JSON in the selected LEC basis")
    inputs.add_argument("--contacts", nargs=len(CONTACT_NAMES), type=float, metavar="C",
                        help="NOC1 manual input. pw order: " + ", ".join(CONTACT_NAMES)
                             + ". nonpw order: " + ", ".join(OPERATOR_NAMES))
    parser.add_argument("--lec-mode", choices=("pw", "nonpw"), default="pw",
                        help="basis of --lecs or --contacts (default: pw)")
    parser.add_argument("--cutoff", type=float, help="Lambda in fm^-1")
    parser.add_argument("--regulator", choices=("exponential", "sharp"))
    parser.add_argument("--exponent", type=float, help="exponential regulator power")
    parser.add_argument("--max-lab-energy", type=float, default=EXTENDED_LAB_ENERGY_MEV)
    parser.add_argument("--points", type=int, default=201)
    parser.add_argument("--initial-phases-deg", nargs=7, type=float, metavar="ANGLE",
                        help="five uncoupled phases, then S bar and D bar threshold branches")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "run" / "fixed_lecs")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args(argv)
    names = CONTACT_NAMES if args.lec_mode == "pw" else OPERATOR_NAMES
    lecs = args.lecs if args.lecs is not None else dict(zip(names, args.contacts))
    _, rows, paths = predict(lecs, args.output, lec_mode=args.lec_mode, cutoff=args.cutoff, regulator=args.regulator,
                             exponent=args.exponent, max_lab_energy_mev=args.max_lab_energy,
                             points=args.points, initial_phases_deg=args.initial_phases_deg,
                             save_plot=not args.no_plot)
    print_thresholds(rows)
    print(*paths, sep="\n")


if __name__ == "__main__":
    main()
