"""CLI and eight-panel plots for the full Appendix-C NLO calculation."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path
from project_paths import DEFAULT_PHASE_DIRECTORY, VERSION

import numpy as np

from lec_json import load_partial_wave_lecs_json
from partial_waves import OBSERVABLES, run_cutoff_scan
from physconst import hc, muac
from reference_data import neutron_lab_kinetic_energy_mev, neutron_proton_cm_momentum_mev_c

LABELS = (
    r"$\delta({}^{1}S_0)$", r"$\delta({}^{1}P_1)$", r"$\delta({}^{3}P_0)$",
    r"$\delta({}^{3}P_1)$", r"$\delta({}^{3}P_2)$",
    r"$\bar\delta_S$", r"$\bar\delta_D$", r"$\bar\epsilon_1$",
)


EXTENDED_LAB_ENERGY_MEV = 41.8


def mark_fit_limit(axis, fit_energy, *, momentum_axis=False):
    position = neutron_proton_cm_momentum_mev_c(fit_energy) if momentum_axis else fit_energy
    axis.axvline(position, color="0.76", ls="--", lw=1.1, zorder=1,
                 label=rf"$T_{{\rm lab}}^{{(\max)}}={fit_energy:g}$ MeV")


def plot_scan(scan, interaction: str, *, fit_max_lab_energy_mev=None, reference=None):
    """Plot all eight angles and optional (momentum in MeV/c, angle in degrees) pairs."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(13, 6), sharex=True,
                             constrained_layout=True)
    for column, (axis, label) in enumerate(zip(axes.flat, LABELS)):
        for index, cutoff in enumerate(scan.cutoffs_fm_inverse):
            axis.plot(scan.momenta_fm_inverse * hc,
                      scan.phase_shifts_deg[index, :, column],
                      label=rf"$\Lambda={cutoff:g}$ fm$^{{-1}}$")
        if fit_max_lab_energy_mev is not None:
            mark_fit_limit(axis, fit_max_lab_energy_mev, momentum_axis=True)
        if reference is not None:
            axis.plot(*reference[column], "o", ms=3.4, mfc="none", mec="black",
                      mew=0.75, label="PWA93 np")
        axis.set_title(label)
        axis.set_ylabel("degrees")
        axis.set_xlabel(r"$p_{\rm rel}$ [MeV/$c$]")
        axis.grid(alpha=0.25)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle(f"{interaction}: {scan.regulator_kind} regulator; iterated NLO; Stapp convention")
    return fig


def plot_lab_comparison(curves, reference, fit_max_lab_energy_mev, regulator_kind,
                        *, plot_max_lab_energy_mev=None):
    """Overlay (cutoff, lab energies, eight angles) curves and PWA93 reference points."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(13, 7), sharex=True, layout="constrained")
    colors = plt.get_cmap("viridis")(np.linspace(0.08, 0.84, len(curves)))
    styles = ("-", "--", "-.", ":")
    for index, (cutoff, energies, angles) in enumerate(curves):
        for column, axis in enumerate(axes.flat):
            axis.plot(energies, angles[:, column], color=colors[index],
                      linestyle=styles[index % len(styles)], lw=1.65, label=f"{cutoff:g}")
    for j, axis in enumerate(axes.flat):
        axis.plot(*reference[j], "o", ms=3.4,
                  mfc="none", mec="black", mew=0.75, label="PWA93 np")
        if fit_max_lab_energy_mev is not None:
            mark_fit_limit(axis, fit_max_lab_energy_mev)
        axis.set_title(LABELS[j])
        axis.grid(alpha=0.22)
    for axis in axes[-1]:
        axis.set_xlabel(r"$T_{\mathrm{lab}}$ [MeV]")
    if plot_max_lab_energy_mev is not None:
        axes.flat[0].set_xlim(0, plot_max_lab_energy_mev)
    fig.supylabel("Angle [deg]")
    fig.suptitle(f"np phase shifts and mixing ({regulator_kind} regulator)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, title=r"$\Lambda$ [fm$^{-1}$]", loc="outside lower center",
               ncol=min(8, len(labels)), frameon=False, fontsize=9)
    return fig


def extended_phase_curve(lecs, cutoff, exponent, regulator_kind, fit_max_lab_energy_mev):
    """Evaluate the fitted interaction up to 41.8 MeV on the PWA93 phase branches."""
    p_end = neutron_proton_cm_momentum_mev_c(EXTENDED_LAB_ENERGY_MEV)
    wave_numbers = np.linspace(0., p_end / hc, 201)
    if 0 < fit_max_lab_energy_mev < EXTENDED_LAB_ENERGY_MEV:
        k_fit = neutron_proton_cm_momentum_mev_c(fit_max_lab_energy_mev) / hc
        wave_numbers = np.unique(np.append(wave_numbers, k_fit))
    scan = scan_phase_grid(lecs, cutoff, wave_numbers, exponent, regulator_kind,
                           np.radians([0, 0, 0, 0, 0, 180, 0]))
    return cutoff, neutron_lab_kinetic_energy_mev(scan.momenta_fm_inverse * hc), scan.phase_shifts_deg[0]


def scan_phase_grid(lecs, cutoff, wave_numbers, exponent, regulator_kind, initial_phases_radians):
    """Solve a fixed-LEC grid, leaving a gap at the sharp loop's singular endpoint."""
    grid = np.asarray(wave_numbers, dtype=float)
    if regulator_kind == "sharp" and grid[0] <= cutoff <= grid[-1]:
        grid = np.unique(np.append(grid, cutoff))
    valid = np.ones(grid.size, dtype=bool)
    if regulator_kind == "sharp":
        valid = ~np.isclose(grid, cutoff, rtol=1e-13, atol=0.)
    scan = run_cutoff_scan(lecs, [cutoff], grid[valid], exponent,
                           initial_phases_radians=initial_phases_radians, regulator_kind=regulator_kind)
    if valid.all():
        return scan
    angles = np.full((1, grid.size, len(OBSERVABLES)), np.nan)
    angles[:, valid, :] = scan.phase_shifts_deg
    return replace(scan, momenta_fm_inverse=grid, phase_shifts_deg=angles)


def write_phase_csv(path, cutoffs, wave_numbers, phase_shifts_deg):
    """Write one row per cutoff and wave number, including np lab and LS energies."""
    momenta = np.asarray(wave_numbers) * hc
    lab_energies = neutron_lab_kinetic_energy_mev(momenta)
    cm_energies = momenta**2 / (2 * muac)
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["cutoff_fm_inverse", "p_rel_MeV_c", "k_fm_inverse",
                         "E_cm_NR_MeV", "T_lab_MeV", *(name + "_deg" for name in OBSERVABLES)])
        for cutoff, curves in zip(cutoffs, phase_shifts_deg):
            for i, angles in enumerate(curves):
                writer.writerow([cutoff, momenta[i], wave_numbers[i], cm_energies[i],
                                 lab_energies[i], *angles])


def save_scan(scan, lecs, output_prefix: str | Path, *, exponent=2.0,
              initial_phases_radians=None, save_plot=True, fit_max_lab_energy_mev=None,
              reference=None) -> tuple[Path, ...]:
    """Save results with the actual scan regulator; exponent is a legacy argument."""
    prefix = Path(output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    npz_path = Path(str(prefix) + ".npz")
    csv_path = Path(str(prefix) + ".csv")
    np.savez_compressed(
        npz_path, schema_version=2, program_version=VERSION, interaction=lecs.interaction,
        source_path=str(lecs.source_path) if lecs.source_path is not None else "", observables=np.asarray(OBSERVABLES),
        convention="NOC1/MEC1; Stapp; rows outgoing, columns incoming",
        approximation="nonperturbative V0+V2", regulator_kind=scan.regulator_kind,
        exponent=np.nan if scan.exponent is None else float(scan.exponent),
        lo_couplings_mev_fm3=lecs.lo_couplings_mev_fm3,
        nlo_s_couplings_mev_fm5=lecs.nlo_couplings_mev_fm5,
        p_couplings_mev_fm5=lecs.p_couplings_mev_fm5,
        sd_coupling_mev_fm5=lecs.sd_coupling_mev_fm5,
        initial_phases_radians=np.asarray(
            [] if initial_phases_radians is None else initial_phases_radians
        ),
        cutoffs_fm_inverse=scan.cutoffs_fm_inverse,
        momenta_fm_inverse=scan.momenta_fm_inverse,
        phase_shifts_deg=scan.phase_shifts_deg,
        scattering_lengths_fm=scan.scattering_lengths_fm,
        scattering_volumes_fm3=scan.scattering_volumes_fm3,
        max_unitarity_errors=scan.max_unitarity_errors,
        max_stapp_reconstruction_errors=scan.max_stapp_reconstruction_errors,
    )
    write_phase_csv(csv_path, scan.cutoffs_fm_inverse, scan.momenta_fm_inverse,
                    scan.phase_shifts_deg)
    paths = (npz_path, csv_path)
    if save_plot:
        import matplotlib.pyplot as plt
        fig = plot_scan(scan, lecs.interaction, fit_max_lab_energy_mev=fit_max_lab_energy_mev,
                        reference=reference)
        png_path = Path(str(prefix) + ".png")
        fig.savefig(png_path, dpi=160)
        plt.close(fig)
        paths += (png_path,)
    return paths


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lecs", type=Path, required=True,
                        help="complete LECSK JSON, or a directory of JSON files")
    parser.add_argument("--cutoffs", type=float, nargs="+", default=[1.3],
                        help="common cutoffs in fm^-1")
    parser.add_argument("--regulator", choices=("exponential", "sharp"), default="exponential")
    parser.add_argument("--exponent", type=float, default=2.0)
    parser.add_argument("--p-max-mev", type=float, default=100.0)
    parser.add_argument("--points", type=int, default=101)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--initial-phases-deg", type=float, nargs=7,
                        metavar="PHASE", help="first-sample branch references: five uncoupled, S bar, D bar")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args(argv)
    args.output = args.output or (DEFAULT_PHASE_DIRECTORY if args.regulator == "exponential"
                                  else DEFAULT_PHASE_DIRECTORY.parent/"sharp_full_nlo_results")
    if args.points < 2 or not np.isfinite(args.p_max_mev) or args.p_max_mev <= 0:
        parser.error("--points must be >=2 and --p-max-mev finite and positive")
    paths = sorted(args.lecs.glob("*.json")) if args.lecs.is_dir() else [args.lecs]
    if not paths:
        parser.error("no JSON files found")
    momenta = np.linspace(0.0, args.p_max_mev / hc, args.points)
    initial = (None if args.initial_phases_deg is None else
               np.radians(args.initial_phases_deg))
    for path in paths:
        lecs = load_partial_wave_lecs_json(path, require_full_nlo=True)
        scan = run_cutoff_scan(lecs, args.cutoffs, momenta, args.exponent,
                               initial_phases_radians=initial, regulator_kind=args.regulator)
        products = save_scan(scan, lecs, args.output / path.stem,
                             exponent=args.exponent, initial_phases_radians=initial,
                             save_plot=not args.no_plot)
        print(f"{lecs.interaction}: max unitarity error = "
              f"{np.max(scan.max_unitarity_errors):.3e}; "
              f"max Stapp reconstruction error = "
              f"{np.max(scan.max_stapp_reconstruction_errors):.3e}")
        print("  " + ", ".join(str(product) for product in products))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
