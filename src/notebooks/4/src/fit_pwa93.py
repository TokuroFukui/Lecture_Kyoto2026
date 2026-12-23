"""Determine nine NLO contacts from np threshold parameters and/or PWA93.

Phase-shift sectors use equal-weight least squares of angles in degrees,
not a statistical chi-square: the supplied tables contain no uncertainties.
The CLI defaults to matching empirical np 1S0 a,r; --singlet-method phase_shifts
restores phase fitting for this sector. The Python fit_contacts default stays
phase_shifts for reproducibility of existing cutoff studies.
The triplet S, D and mixing observables share three LECs and are fitted
simultaneously. No independent D-D contact is introduced at this order.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

import lec_json
from normalization import LEGACY_TO_APPENDIX_C_PARTIAL_WAVE
from partial_waves import (
    NLOPartialWaveSolver, OBSERVABLES, S_FACTOR, _loop_moments,
    extract_stapp, phase_shifts, run_cutoff_scan,
)
from physconst import hc
from project_paths import PWA93_DIRECTORY, DEFAULT_FIT_DIRECTORY, DEFAULT_ERE_FIT_DIRECTORY
from effective_range import NP_SINGLET, match_singlet, threshold_parameters
from reference_data import load_nn_online_phase_table
from regulators import make_regulator, regulator_metadata
from project_paths import VERSION

FILENAMES = (
    'PWA93_1S0_np.txt', 'PWA93_1P1_np.txt', 'PWA93_3P0_np.txt',
    'PWA93_3P1_np.txt', 'PWA93_3P2_np.txt', 'PWA93_3S1_np.txt',
    'PWA93_3D1_np.txt', 'PWA93_3S1-3D1_mixing_np.txt',
)
PARAMETERS = lec_json.CONTACT_NAMES


@dataclass(frozen=True)
class PWAData:
    lab_energies_mev: np.ndarray
    momenta_fm_inverse: np.ndarray
    angles_deg: np.ndarray
    source_paths: tuple[Path, ...]
    source_sha256: tuple[str, ...] = ()


def load_fit_data(directory, max_lab_energy_mev=15.0) -> PWAData:
    """Read eight np nuclear-bar tables on their shared positive energy grid.

    The caller must establish the Stapp convention of the source files.
    Reject mismatched grids instead of silently interpolating reference data.
    """
    if not np.isfinite(max_lab_energy_mev) or max_lab_energy_mev <= 0:
        raise ValueError('maximum lab energy must be finite and positive')
    paths = tuple((Path(directory)/name).resolve() for name in FILENAMES)
    hashes = tuple(hashlib.sha256(path.read_bytes()).hexdigest() for path in paths)
    tables = [load_nn_online_phase_table(path) for path in paths]
    if hashes != tuple(hashlib.sha256(path.read_bytes()).hexdigest() for path in paths):
        raise ValueError('PWA93 inputs changed while reading; retry after the update finishes')
    selected, energies, momenta = [], None, None
    for table in tables:
        keep = (table.lab_energies_mev > 0) & (table.lab_energies_mev <= max_lab_energy_mev)
        grid = table.lab_energies_mev[keep]
        if len(grid) < 2 or np.any(np.diff(grid) <= 0):
            raise ValueError(f'at least two distinct positive energies are required: {table.source_path}')
        if energies is not None and not np.array_equal(grid, energies):
            raise ValueError('all eight PWA93 files must share the fit energy grid')
        energies = grid
        momenta = table.momenta_mev_c[keep]/hc
        selected.append(table.phase_shifts_deg[keep])
    return PWAData(energies, momenta, np.column_stack(selected), paths, hashes)


def _solver(parameters, cutoff, exponent, regulator_kind="exponential"):
    return NLOPartialWaveSolver(
        (parameters[0], parameters[2]), (parameters[1], parameters[3]),
        parameters[5:9], parameters[4], cutoff, exponent, regulator_kind=regulator_kind,
    )


def _phase_difference(degrees, target):
    # Phases are defined modulo 180 degrees. This also avoids artificial
    # principal-argument jumps during the search; mixing is not wrapped.
    return (degrees-target+90.0) % 180.0 - 90.0


def fit_contacts(data: PWAData, cutoff_fm_inverse=1.3, exponent=2.0,
                 *, max_nfev=1500, initial_parameters=None,
                 extra_starts=None, record_candidates=False,
                 singlet_method='phase_shifts', singlet_target=NP_SINGLET, regulator_kind='exponential'):
    """Fit independent sectors with multiple S-wave starting points.

    Returns internal-unit parameters, model angles, and solver diagnostics.
    Every optimization uses the full coupled solver. Multiple starts explore
    discrete solutions; among fits indistinguishable at numerical precision,
    prefer the smaller scaled coupling norm. No global-minimum or unique
    inverse-potential claim is made.

    ``initial_parameters`` supplies one or more complete nine-LEC starting
    vectors, in addition to the historical starts. ``extra_starts`` maps
    sector names to additional sector-specific starting vectors. These are
    useful for cutoff continuation and independent optimization audits.
    The objective and default starting points are unchanged.
    With ``singlet_method='effective_range'``, only the 1S0 sector instead
    matches the empirical scattering length and effective range exactly.
    Its phase shifts then provide a prediction, not part of the objective.
    """
    # Validate settings before optimization and prime the shared loop cache.
    _solver(np.zeros(9), cutoff_fm_inverse, exponent, regulator_kind)
    if regulator_kind == 'sharp' and np.any(data.momenta_fm_inverse >= cutoff_fm_inverse):
        raise ValueError('sharp-cutoff fit requires all data momenta k < Lambda')
    for k in data.momenta_fm_inverse:
        _loop_moments(float(k), float(cutoff_fm_inverse), exponent, regulator_kind)
    target = data.angles_deg
    if target.shape != (len(data.momenta_fm_inverse), 8) or not np.all(np.isfinite(target)):
        raise ValueError('fit data must contain eight finite observables per momentum')
    parameters = np.zeros(9)
    diagnostics = {}
    initial = np.empty((0,9)) if initial_parameters is None else np.atleast_2d(
        np.asarray(initial_parameters,dtype=float))
    if initial.ndim != 2 or initial.shape[1] != 9 or not np.all(np.isfinite(initial)):
        raise ValueError('initial_parameters must be finite with shape (9,) or (n,9)')
    extra_starts = {} if extra_starts is None else extra_starts

    def model(p):
        solver = _solver(p, cutoff_fm_inverse, exponent, regulator_kind)
        pairs = [solver.smat(float(k)) for k in data.momenta_fm_inverse]
        uncoupled = np.degrees(.5*np.angle(np.array([pair[0] for pair in pairs])))
        stapp = np.degrees(extract_stapp(
            np.array([pair[1] for pair in pairs]),
            initial_phases_radians=np.radians(target[0, 5:7]),
        ))
        return np.column_stack((uncoupled, stapp))

    def optimize(name, indices, columns, starts, scales):
        base = parameters.copy()
        starts = list(starts) + [p[indices] for p in initial]
        starts += list(extra_starts.get(name, ()))
        if any(np.asarray(s).shape != (len(indices),) or not np.all(np.isfinite(s))
               for s in starts):
            raise ValueError(f'{name}: invalid additional starting vector')
        def residual(values):
            p = base.copy()
            p[indices] = values
            try:
                prediction = model(p)
                errors = _phase_difference(prediction, target)
                errors[:, 7] = prediction[:, 7]-target[:, 7]
                return errors[:, columns].ravel()
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                return np.full(len(data.momenta_fm_inverse)*len(columns), 1e6)
        candidates = []
        attempts = []
        for start in starts:
            result = least_squares(residual, start, x_scale=scales,
                                   method='trf', jac='2-point', loss='linear',
                                   max_nfev=max_nfev, ftol=1e-11,
                                   xtol=1e-11, gtol=1e-9)
            if record_candidates:
                attempts.append(dict(start=np.asarray(start).tolist(),
                                     solution=result.x.tolist(),
                                     cost_deg2=float(2*result.cost),
                                     success=bool(result.success), nfev=int(result.nfev),
                                     message=result.message))
            if result.success and np.isfinite(result.cost) and result.cost < 1e10:
                candidates.append(result)
        if not candidates:
            raise RuntimeError(f'{name}: no starting point converged')
        minimum = min(r.cost for r in candidates)
        near = [r for r in candidates if r.cost <= minimum + max(1e-10, minimum*1e-7)]
        best = min(near, key=lambda r: np.linalg.norm(r.x/np.asarray(scales)))
        parameters[indices] = best.x
        diagnostics[name] = dict(success=bool(best.success), cost_deg2=float(2*best.cost),
                                 nfev=int(best.nfev), optimality=float(best.optimality),
                                 converged_starts=len(candidates), starts=len(starts),
                                 message=best.message)
        if record_candidates:
            diagnostics[name]['attempts'] = attempts

    if singlet_method == 'effective_range':
        matched = match_singlet(cutoff_fm_inverse, exponent, singlet_target, regulator_kind=regulator_kind)
        parameters[:2] = matched['C0_1S0'], matched['C2_1S0']
        diagnostics['1S0'] = matched
    elif singlet_method == 'phase_shifts':
        optimize('1S0', [0, 1], [0],
                 [[c0, c2] for c0 in (-30., -60., -100.) for c2 in (-15., 0., 15.)], [80., 20.])
    else:
        raise ValueError('singlet_method must be phase_shifts or effective_range')
    optimize('3S1-3D1', [2, 3, 4], [5, 6, 7],
             [[c0, c2, csd] for c0, c2 in [(-60.,0.),(-100.,15.),(-150.,40.),(-30.,-15.)]
              for csd in (-10., 10.)], [100., 30., 10.])
    for j, channel in enumerate(lec_json.P_CHANNELS):
        # Invert the rank-one P-wave formula separately at each data point
        # to obtain a starting estimate, then fit all energies together.
        k = data.momenta_fm_inverse
        i1 = np.array([_loop_moments(float(q), float(cutoff_fm_inverse), exponent, regulator_kind)[1].real for q in k])
        u2 = make_regulator(cutoff_fm_inverse, exponent, regulator_kind)(k)**2
        delta = np.radians(target[:, j+1])
        nonzero = np.abs(np.tan(delta)) > 1e-12
        estimates = 1/(i1[nonzero]-S_FACTOR*k[nonzero]**3*u2[nonzero]/np.tan(delta[nonzero]))
        seed = float(np.median(estimates)) if len(estimates) else 0.
        optimize(channel, [5+j], [1+j], [[seed], [0.]], [max(abs(seed), 10.)])
    prediction = model(parameters)
    # Align reported scalar phases with the supplied PWA branches.
    prediction[:, :7] = target[:, :7] + _phase_difference(prediction[:, :7], target[:, :7])
    diagnostics['1S0']['threshold_parameters'] = threshold_parameters(
        parameters[0], parameters[1], cutoff_fm_inverse, exponent, regulator_kind=regulator_kind,
    )
    return parameters, prediction, diagnostics


def save_extended_comparison(path, fits, data_directory, fit_max_lab_energy_mev, *,
                             regulator_kind, exponent):
    """Plot fixed-LEC predictions and np reference data through T_lab = 41.8 MeV."""
    import matplotlib.pyplot as plt
    from full_nlo_scan import EXTENDED_LAB_ENERGY_MEV, extended_phase_curve, plot_lab_comparison

    reference = []
    for name in FILENAMES:
        table = load_nn_online_phase_table(Path(data_directory) / name)
        keep = (table.lab_energies_mev > 0) & (table.lab_energies_mev <= EXTENDED_LAB_ENERGY_MEV)
        reference.append((table.lab_energies_mev[keep], table.phase_shifts_deg[keep]))
    curves = [extended_phase_curve(lecs, cutoff, exponent, regulator_kind, fit_max_lab_energy_mev)
              for cutoff, lecs in fits]
    fig = plot_lab_comparison(curves, reference, fit_max_lab_energy_mev, regulator_kind,
                              plot_max_lab_energy_mev=EXTENDED_LAB_ENERGY_MEV)
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return Path(path)


def export_fit(parameters, data, prediction, diagnostics, output_directory,
               cutoff_fm_inverse=1.3, exponent=2.0, max_lab_energy_mev=15.0, *, regulator_kind="exponential"):
    """Export fitted contacts in NOC2/MEC2 plus provenance, fit quality and plot."""
    make_regulator(cutoff_fm_inverse, exponent, regulator_kind)
    if regulator_kind == 'sharp' and np.any(data.momenta_fm_inverse >= cutoff_fm_inverse):
        raise ValueError('sharp-cutoff fit requires all data momenta k < Lambda')
    current_hashes = tuple(hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in data.source_paths)
    if data.source_sha256 and current_hashes != data.source_sha256:
        raise ValueError('PWA93 inputs changed during the fit; reload and refit before exporting')
    root = Path(output_directory)
    root.mkdir(parents=True, exist_ok=True)
    lo_factor = lec_json.LO_UNIT_TO_MEV_FM3 * LEGACY_TO_APPENDIX_C_PARTIAL_WAVE
    nlo_factor = lec_json.NLO_UNIT_TO_MEV_FM5 * LEGACY_TO_APPENDIX_C_PARTIAL_WAVE
    p = parameters
    singlet_method = diagnostics.get('1S0', {}).get('method', 'phase_shifts')
    objective = ('1S0: exact empirical scattering-length/effective-range matching; '
                 'remaining seven observables: unweighted squared angle residuals in degrees'
                 if singlet_method == 'effective_range' else
                 'unweighted sum of squared angle residuals in degrees; no statistical uncertainties supplied')
    metadata = dict(
        program_version=VERSION,
        regulator=regulator_metadata(cutoff_fm_inverse, exponent, regulator_kind),
        convention='Nuclear bar (Stapp), confirmed by data provider',
        max_lab_energy_mev=float(max_lab_energy_mev),
        actual_lab_energies_mev=data.lab_energies_mev.tolist(),
        objective=objective,
        singlet_fit_method=singlet_method,
        singlet_threshold_parameters=threshold_parameters(
            p[0], p[1], cutoff_fm_inverse, exponent, regulator_kind=regulator_kind,
        ),
        observables=list(OBSERVABLES),
        rms_residuals_deg=np.sqrt(np.mean((prediction-data.angles_deg)**2, axis=0)).tolist(),
        source_files=[dict(path=str(path), sha256=digest)
                      for path, digest in zip(data.source_paths, current_hashes)],
        optimization=diagnostics,
        deuteron_binding_energy_fitted=False,
    )
    suffix = "sharp" if regulator_kind == "sharp" else f"n{exponent:g}"
    payload = dict(
        schema_version=1, interaction=(f'NP_NLO_1S0_ERE_Lambda{cutoff_fm_inverse:g}_{suffix}'
                                      if singlet_method == 'effective_range' else
                                      f'PWA93_NLO_Lambda{cutoff_fm_inverse:g}_{suffix}'),
        normalization=lec_json.FIT_NORMALIZATION,
        cutoff_policy='Fitted at the regulator in fit.regulator; refit after changing it.',
        lecs=dict(
            lo=dict(unit='1e4 GeV^-2', values=dict(C1S0=p[0]/lo_factor, C3S1=p[2]/lo_factor)),
            nlo=dict(unit='1e4 GeV^-4', values=dict(
                C1S0=p[1]/nlo_factor, C3S1=p[3]/nlo_factor, C3S1_3D1=p[4]/nlo_factor,
                **{key: p[5+j]/nlo_factor for j, key in enumerate(lec_json.P_JSON_LEC_KEYS)}))),
        fit=metadata,
    )
    lec_path = root/'lecs_PWA93_NLO.json'
    lec_path.write_text(json.dumps(payload, indent=2)+'\n')
    np.savetxt(root/'fit_residuals.csv', np.column_stack((
        data.lab_energies_mev, data.angles_deg, prediction, prediction-data.angles_deg)),
        delimiter=',', header=','.join(['T_lab_MeV']+[
            f'{kind}_{name}_deg' for kind in ('PWA93','model','residual') for name in OBSERVABLES]), comments='')
    lecs = lec_json.load_partial_wave_lecs_json(lec_path, require_full_nlo=True)
    # Save smooth curves on the same physical branch as the PWA targets.
    initial = np.radians([0,0,0,0,0,180,0])
    momenta = np.linspace(0, data.momenta_fm_inverse[-1], 101)
    scan = run_cutoff_scan(lecs, [cutoff_fm_inverse], momenta, exponent,
                           initial_phases_radians=initial, regulator_kind=regulator_kind)
    from full_nlo_scan import plot_scan, save_scan
    save_scan(scan, lecs, root/'phase_shifts', exponent=exponent,
              initial_phases_radians=initial, save_plot=False)
    fig = plot_scan(scan, lecs.interaction, fit_max_lab_energy_mev=max_lab_energy_mev)
    for column, axis in enumerate(fig.axes):
        axis.plot(data.momenta_fm_inverse*hc, data.angles_deg[:, column],
                  'o', ms=4, mfc='none', color='black', label='PWA93 np')
    fig.axes[0].legend(fontsize=8)
    fig.savefig(root/'fit_comparison.png', dpi=160)
    import matplotlib.pyplot as plt
    plt.close(fig)
    metadata['internal_parameter_names'] = list(PARAMETERS)
    metadata['internal_parameters'] = parameters.tolist()
    metadata['internal_units'] = ['MeV fm^3', 'MeV fm^5', 'MeV fm^3'] + ['MeV fm^5']*6
    metadata['max_unitarity_error'] = float(scan.max_unitarity_errors.max())
    metadata['max_stapp_reconstruction_error'] = float(scan.max_stapp_reconstruction_errors.max())
    metadata['scattering_lengths_fm'] = scan.scattering_lengths_fm[0].tolist()
    (root/'fit_report.json').write_text(json.dumps(metadata, indent=2)+'\n')
    return lec_path, metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=PWA93_DIRECTORY)
    parser.add_argument('--cutoff', type=float, default=1.3)
    parser.add_argument('--regulator', choices=('exponential','sharp'), default='exponential')
    parser.add_argument('--exponent', type=float, default=2.0)
    parser.add_argument('--max-lab-energy', type=float, default=15.0)
    parser.add_argument('--singlet-method', choices=('phase_shifts', 'effective_range'),
                        default='effective_range', help='1S0 fitting input; other channels always use PWA93')
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args(argv)
    data = load_fit_data(args.data, args.max_lab_energy)
    p, prediction, diagnostics = fit_contacts(data, args.cutoff, args.exponent,
                                             singlet_method=args.singlet_method, regulator_kind=args.regulator)
    output = args.output or (DEFAULT_ERE_FIT_DIRECTORY
                            if args.singlet_method == 'effective_range' else DEFAULT_FIT_DIRECTORY)
    if args.output is None and args.regulator == 'sharp':
        output = output.parent / ('sharp_' + output.name)
    path, report = export_fit(p, data, prediction, diagnostics, output,
                              args.cutoff, args.exponent, args.max_lab_energy, regulator_kind=args.regulator)
    lecs = lec_json.load_partial_wave_lecs_json(path, require_full_nlo=True)
    save_extended_comparison(output / "fit_comparison_41.8MeV.png", [(args.cutoff, lecs)],
                             args.data, args.max_lab_energy, regulator_kind=args.regulator,
                             exponent=args.exponent)
    print(f'Wrote {path}')
    for name, rms in zip(OBSERVABLES, report['rms_residuals_deg']):
        print(f'{name:16s} RMS residual = {rms:.6g} deg')
    threshold = report['singlet_threshold_parameters']
    print(f"np 1S0 scattering length a = {threshold['scattering_length_fm']:.8f} fm")
    print(f"np 1S0 effective range r = {threshold['effective_range_fm']:.8f} fm")
    print(f"max unitarity error = {report['max_unitarity_error']:.3e}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
