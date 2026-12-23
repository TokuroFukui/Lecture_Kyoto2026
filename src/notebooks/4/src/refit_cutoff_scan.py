"""Refit nine NLO LECs at every cutoff and audit the S-D solution.

This differs from partial_waves.run_cutoff_scan, which holds LECs fixed.
The default study uses the confirmed np nuclear-bar PWA93 input, n=2,
unweighted degree residuals, and 0 < T_lab <= 15 MeV.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import scipy

from fit_pwa93 import load_fit_data,fit_contacts,export_fit,_solver
from partial_waves import OBSERVABLES,phase_shifts
from coupled_diagnostics import audit_sd_fit
from project_paths import PWA93_DIRECTORY, DEFAULT_RUN_DIRECTORY
from lec_tables import export_cutoff_lecs
from reference_data import neutron_lab_kinetic_energy_mev

DEFAULT_CUTOFFS=(.5,.6,.7,.8,.9,1.,1.05,1.1,1.15,1.2,1.3,1.5,1.8,2.,2.5)


def runtime_provenance():
    """Record the implementation and library versions used by the study."""
    directory = Path(__file__).resolve().parent
    names = ('refit_cutoff_scan.py', 'coupled_diagnostics.py', 'fit_pwa93.py',
             'partial_waves.py', 'integ_green.py', 'regulators.py',
             'lec_json.py', 'normalization.py', 'physconst.py', 'reference_data.py',
             'project_paths.py', 'lec_tables.py', 'full_nlo_scan.py')
    return dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                code_sha256={name: hashlib.sha256((directory/name).read_bytes()).hexdigest()
                             for name in names})


def run_study(data_directory,output_directory,cutoffs=DEFAULT_CUTOFFS,
              max_lab_energy_mev=15.,random_starts=24,seed=20261116, *, regulator_kind="exponential", exponent=2.):
    data=load_fit_data(data_directory,max_lab_energy_mev)
    root=Path(output_directory);root.mkdir(parents=True,exist_ok=True)
    cutoffs=np.asarray(cutoffs,dtype=float)
    if cutoffs.ndim!=1 or len(cutoffs)==0 or np.any(~np.isfinite(cutoffs)) or np.any(cutoffs<=0):
        raise ValueError('cutoffs must be finite, positive, nonempty and one-dimensional')
    if np.any(np.diff(cutoffs)<=0):raise ValueError('cutoffs must be strictly increasing')
    if len({f'{c:.3f}' for c in cutoffs}) != len(cutoffs):
        raise ValueError('cutoffs must differ at the output resolution of 0.001 fm^-1')
    if int(random_starts) != random_starts or random_starts < 0:
        raise ValueError('random_starts must be a non-negative integer')
    # Independently refit the reference point; no cached LECs are required.
    reference,_,_=fit_contacts(data,1.3,exponent,regulator_kind=regulator_kind)
    previous=None;records=[]
    for cutoff in cutoffs:
        label=f'Lambda_{cutoff:.3f}'
        folder=root/label
        scaling=np.full(9,(1.3/cutoff)**3);scaling[[0,2]]=1.3/cutoff
        seeds=[reference*scaling]
        if previous is not None:seeds.append(previous)
        p,y,info=fit_contacts(data,cutoff,exponent,max_nfev=500,regulator_kind=regulator_kind,
                             initial_parameters=seeds,record_candidates=True)
        baseline_rms=np.sqrt(np.mean((y-data.angles_deg)**2,axis=0))
        audited,angles,audit=audit_sd_fit(
            data,cutoff,[p[2:5],seeds[0][2:5]],random_starts=random_starts,
            seed=seed,global_search=bool(np.isclose(cutoff,.7) or np.isclose(cutoff,1.3)),
            regulator_kind=regulator_kind,exponent=exponent)
        audit_rms=np.sqrt(np.mean((angles-data.angles_deg[:,5:8])**2,axis=0))
        # Check the independent algebra against the physical 3x3 solver.
        check_p=p.copy();check_p[2:5]=audited
        check=phase_shifts(_solver(check_p,cutoff,exponent,regulator_kind),data.momenta_fm_inverse,
                          initial_phases_radians=np.radians([0,0,0,0,0,180,0]))
        audit_error=float(np.max(np.abs(check.phase_shifts_deg[:,5:8]-angles)))
        if audit_error>1e-6:raise RuntimeError(f'{label}: audit/direct solver mismatch {audit_error:g}')
        if audit['boundary_limited']:
            raise RuntimeError(f'{label}: equivalent fit reached a coordinate search boundary')
        if np.sum(audit_rms**2)<np.sum(baseline_rms[5:8]**2)-1e-9:
            p,y,info=fit_contacts(data,cutoff,exponent,max_nfev=500,regulator_kind=regulator_kind,
                                 initial_parameters=[*seeds,check_p],record_candidates=True)
        _,report=export_fit(p,data,y,info,folder,cutoff,exponent,max_lab_energy_mev,regulator_kind=regulator_kind)
        (folder/'sd_optimization_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
        rms=np.sqrt(np.mean((y-data.angles_deg)**2,axis=0))
        record=dict(cutoff_fm_inverse=float(cutoff),rms_deg=rms.tolist(),
                    overall_rms_deg=float(np.sqrt(np.mean(rms*rms))),
                    coupled_rms_deg=float(np.sqrt(np.mean(rms[5:8]**2))),
                    parameters=p.tolist(),angles_at_max_energy_deg=y[-1].tolist(),
                    max_unitarity_error=report['max_unitarity_error'],
                    max_stapp_reconstruction_error=report['max_stapp_reconstruction_error'],
                    equivalent_solver_error_deg=audit_error,
                    audit_cost_improvement_deg2=float(len(data.lab_energies_mev)*
                        (np.sum(baseline_rms[5:8]**2)-np.sum(audit_rms**2))),
                    audit_boundary_limited=audit['boundary_limited'],
                    relative_directory=label)
        records.append(record);previous=p
        (root/'scan_records.json').write_text(json.dumps(records,indent=2)+'\n')
        export_cutoff_lecs(root, records)
        print(f'Lambda={cutoff:.3f}: S,D,epsilon RMS={rms[5]:.6g}, {rms[6]:.6g}, {rms[7]:.6g} deg; '
              f'all-channel RMS={record["overall_rms_deg"]:.6g}',flush=True)
    with (root/'summary.csv').open('w',newline='') as stream:
        w=csv.writer(stream)
        w.writerow(['cutoff_fm_inverse',*[name+'_RMS_deg' for name in OBSERVABLES],
                    'all_RMS_deg','coupled_RMS_deg','unitarity_error','equivalent_solver_error_deg'])
        for r in records:w.writerow([r['cutoff_fm_inverse'],*r['rms_deg'],r['overall_rms_deg'],
                                      r['coupled_rms_deg'],r['max_unitarity_error'],r['equivalent_solver_error_deg']])
    # An explicitly separate sensitivity test: no change to the main objective.
    weights=[]
    for multiplier in (0.,1.,3.,10.,30.):
        p,y,info=audit_sd_fit(data,1.3,[reference[2:5]],random_starts=16,seed=seed,
                             weights=(1.,multiplier,1.),regulator_kind=regulator_kind,exponent=exponent)
        rms=np.sqrt(np.mean((y-data.angles_deg[:,5:8])**2,axis=0))
        weights.append(dict(D_residual_multiplier=multiplier,D_squared_error_weight=multiplier**2,
                            rms_deg=rms.tolist(),parameters=p.tolist(),
                            last_angles_deg=y[-1].tolist(),diagnostics=info))
    (root/'D_weight_sensitivity.json').write_text(json.dumps(weights,indent=2)+'\n')
    # High cutoff: search the real-LEC image using bounded equivalent coordinates.
    high_p,high_y,high_info=audit_sd_fit(data,3.,[reference[2:5]],random_starts=32,seed=seed,regulator_kind=regulator_kind,exponent=exponent)
    high=dict(cutoff_fm_inverse=3.,rms_deg=np.sqrt(np.mean((high_y-data.angles_deg[:,5:8])**2,axis=0)).tolist(),
              parameters=high_p.tolist(),audit=high_info,
              interpretation='Coordinate-boundary probe only; excluded from accepted finite-LEC fits.')
    (root/'high_cutoff_boundary_probe.json').write_text(json.dumps(high,indent=2)+'\n')
    summary=dict(regulator_kind=regulator_kind,exponent=None if regulator_kind == 'sharp' else exponent,
                 regulator='Theta(Lambda-p)' if regulator_kind == 'sharp' else f'exp[-(p/Lambda)^{exponent:g}]',fit_max_lab_energy_mev=max_lab_energy_mev,
                 fit_energies_mev=data.lab_energies_mev.tolist(),observables=list(OBSERVABLES),
                 objective='sum of squared angle residuals in degrees, all points and channels equally weighted',
                 source_files=[dict(path=str(p),sha256=h) for p,h in zip(data.source_paths,data.source_sha256)],
                 random_starts=random_starts,seed=seed,
                 best_overall=min(records,key=lambda r:r['overall_rms_deg'])['cutoff_fm_inverse'],
                 best_coupled=min(records,key=lambda r:r['coupled_rms_deg'])['cutoff_fm_inverse'],
                 best_D=min(records,key=lambda r:r['rms_deg'][6])['cutoff_fm_inverse'],
                 best_mixing=min(records,key=lambda r:r['rms_deg'][7])['cutoff_fm_inverse'],
                 bound_state_energy_fitted=False,
                 runtime=runtime_provenance())
    (root/'study_metadata.json').write_text(json.dumps(summary,indent=2)+'\n')
    plot_study(root,data,records,regulator_kind=regulator_kind,exponent=exponent,
               fit_max_lab_energy_mev=max_lab_energy_mev)
    plot_extended_cutoff_comparison(root, records, data_directory, max_lab_energy_mev,
                                    regulator_kind=regulator_kind, exponent=exponent)
    return records


def plot_all_channel_comparison(root, data, records, *, regulator_kind="exponential",
                                fit_max_lab_energy_mev=None):
    """Overlay the original fit-range curves stored for each cutoff."""
    import matplotlib.pyplot as plt
    from full_nlo_scan import plot_lab_comparison

    root = Path(root)
    if fit_max_lab_energy_mev is None:
        metadata_path = root / "study_metadata.json"
        if metadata_path.is_file():
            fit_max_lab_energy_mev = json.loads(metadata_path.read_text())["fit_max_lab_energy_mev"]
    curves = []
    for record in records:
        table = np.genfromtxt(root / record["relative_directory"] / "phase_shifts.csv",
                              delimiter=",", names=True, ndmin=1)
        energies = neutron_lab_kinetic_energy_mev(table["p_rel_MeV_c"])
        angles = np.column_stack([table[name + "_deg"] for name in OBSERVABLES])
        curves.append((record["cutoff_fm_inverse"], energies, angles))
    reference = [(data.lab_energies_mev, column) for column in data.angles_deg.T]
    fig = plot_lab_comparison(curves, reference, fit_max_lab_energy_mev, regulator_kind)
    path = root / "all_channels_comparison.png"
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_extended_cutoff_comparison(root, records, data_directory, fit_max_lab_energy_mev,
                                    *, regulator_kind="exponential", exponent=2.):
    """Use the LEC file from each accepted fit, including previously saved studies."""
    from lec_json import load_partial_wave_lecs_json
    from fit_pwa93 import save_extended_comparison

    root = Path(root)
    fits = [(row["cutoff_fm_inverse"], load_partial_wave_lecs_json(
                root / row["relative_directory"] / "lecs_PWA93_NLO.json", require_full_nlo=True))
            for row in records]
    return save_extended_comparison(root / "all_channels_comparison_41.8MeV.png",
                                    fits, data_directory, fit_max_lab_energy_mev,
                                    regulator_kind=regulator_kind, exponent=exponent)


def plot_study(root,data,records,*,regulator_kind="exponential",exponent=2.,fit_max_lab_energy_mev=None):
    import matplotlib.pyplot as plt
    from full_nlo_scan import LABELS
    plot_all_channel_comparison(root, data, records, regulator_kind=regulator_kind,
                                fit_max_lab_energy_mev=fit_max_lab_energy_mev)
    lambdas=np.array([r['cutoff_fm_inverse'] for r in records])
    rms=np.array([r['rms_deg'] for r in records])
    fig,axes=plt.subplots(2,4,figsize=(13,6),layout='constrained')
    for j,axis in enumerate(axes.flat):
        axis.plot(lambdas,rms[:,j],'o-',ms=3);axis.axvline(1.3,color='grey',ls=':',lw=1)
        axis.set(xlabel=r'$\Lambda$ [fm$^{-1}$]',ylabel='RMS [deg]',title=LABELS[j]);axis.grid(alpha=.25)
    fig.suptitle('All eight observables; equal weights; LECs refitted at each cutoff')
    fig.savefig(root/'all_channels_rms.png',dpi=180);plt.close(fig)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=PWA93_DIRECTORY)
    p.add_argument('--output',type=Path,default=None)
    p.add_argument('--regulator',choices=('exponential','sharp'),default='exponential')
    p.add_argument('--exponent',type=float,default=2.)
    p.add_argument('--cutoffs',type=float,nargs='+',default=DEFAULT_CUTOFFS)
    p.add_argument('--max-lab-energy',type=float,default=15.)
    p.add_argument('--random-starts',type=int,default=24)
    a=p.parse_args(argv)
    output = a.output or (DEFAULT_RUN_DIRECTORY if a.regulator == 'exponential' else DEFAULT_RUN_DIRECTORY/'sharp_cutoff_refits')
    run_study(a.data,output,a.cutoffs,a.max_lab_energy,a.random_starts,
              regulator_kind=a.regulator,exponent=a.exponent)
    return 0

if __name__=='__main__':raise SystemExit(main())
