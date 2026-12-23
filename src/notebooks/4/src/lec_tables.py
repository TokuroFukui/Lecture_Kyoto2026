"""Display and export the final fitted contacts in internal NOC1/MEC1 units.

These values come from fit_report.json, not optimizer starting points or audit
candidates. No conversion from the LECSK input-file normalization is applied.
"""

import csv
from html import escape
import json
import math
from pathlib import Path

from fit_pwa93 import PARAMETERS

UNITS = tuple('MeV fm^3' if name.startswith('C0_') else 'MeV fm^5' for name in PARAMETERS)
VALUE_COLUMNS = tuple(name+'_'+unit.replace(' ', '_').replace('^', '')
                      for name, unit in zip(PARAMETERS, UNITS))
CSV_COLUMNS = ('regulator_kind', 'exponent', 'cutoff_fm_inverse',
               'singlet_fit_method', 'fit_max_lab_energy_mev', *VALUE_COLUMNS,
               'relative_directory')


def _internal_parameters(report):
    names = report['internal_parameter_names']
    values = report['internal_parameters']
    units = report['internal_units']
    if (len(names) != len(PARAMETERS) or len(set(names)) != len(names)
            or set(names) != set(PARAMETERS) or len(values) != len(names)
            or len(units) != len(names)):
        raise ValueError('fit report must contain the nine named NLO contacts and units')
    entries = dict(zip(names, zip(values, units)))
    result = []
    for name, expected_unit in zip(PARAMETERS, UNITS):
        value, unit = entries[name]
        if unit != expected_unit or not math.isfinite(float(value)):
            raise ValueError(f'{name}: expected a finite value in {expected_unit}')
        result.append(float(value))
    return result


def _html_table(headers, rows, caption):
    def cells(tag, values):
        return ''.join(f'<{tag}>{escape(str(value))}</{tag}>' for value in values)
    header = '<tr>'+cells('th', headers)+'</tr>'
    body = ''.join('<tr>'+cells('td', row)+'</tr>' for row in rows)
    return ('<div style="overflow-x:auto"><table>'
            f'<caption>{escape(caption)}</caption><thead>{header}</thead>'
            f'<tbody>{body}</tbody></table></div>')


def fit_lecs_html(report):
    """Nine-contact table for a fresh fit or an existing saved fit report."""
    values = _internal_parameters(report)
    settings = report['regulator']
    kind = settings.get('kind', 'exponential')
    exponent = '' if kind == 'sharp' else f", n={settings['exponent']:g}"
    caption = (f"Final fitted LECs: {kind}{exponent}, Λ={settings['cutoff_fm_inverse']:g} fm⁻¹; "
               f"1S0: {report.get('singlet_fit_method', 'phase_shifts')}; NOC1/MEC1, dp p²")
    rows = [(name, format(value, '.10g'), unit.replace('^3', '³').replace('^5', '⁵'))
            for name, value, unit in zip(PARAMETERS, values, UNITS)]
    return _html_table(('LEC', 'Value', 'Unit'), rows, caption)


def export_cutoff_lecs(output_directory, records=None):
    """Write one full-precision row per accepted cutoff; return CSV path, rows.

    Load each final report and check it against the scan record to avoid
    silently combining stale results. Passing records selects the current
    scan; otherwise scan_records.json supplies the accepted cutoff list.
    """
    root = Path(output_directory)
    if records is None:
        records = json.loads((root/'scan_records.json').read_text())
    if not records:
        raise ValueError('no accepted cutoff fits to export')
    rows = []
    seen = set()
    for record in records:
        cutoff = float(record['cutoff_fm_inverse'])
        if not math.isfinite(cutoff) or cutoff <= 0 or cutoff in seen:
            raise ValueError('cutoffs must be distinct finite positive values')
        seen.add(cutoff)
        relative = record['relative_directory']
        report = json.loads((root/relative/'fit_report.json').read_text())
        settings = report['regulator']
        if not math.isclose(cutoff, settings['cutoff_fm_inverse'], rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f'{relative}: cutoff differs from scan record')
        values = _internal_parameters(report)
        recorded = record['parameters']
        if (len(recorded) != len(values) or any(not math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12)
                                               for a,b in zip(values, recorded))):
            raise ValueError(f'{relative}: final LECs differ from scan record')
        rows.append(dict(regulator_kind=settings.get('kind', 'exponential'),
                         exponent=settings.get('exponent'), cutoff_fm_inverse=cutoff,
                         singlet_fit_method=report.get('singlet_fit_method', 'phase_shifts'),
                         fit_max_lab_energy_mev=report['max_lab_energy_mev'],
                         **dict(zip(VALUE_COLUMNS, values)), relative_directory=relative))
    rows.sort(key=lambda row: row['cutoff_fm_inverse'])
    path = root/'lecs_by_cutoff.csv'
    # csv writes float repr, preserving the saved numerical precision.
    # exponent=None becomes an empty field for sharp cutoffs.
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path, rows


def cutoff_lecs_html(rows):
    """Cutoff-by-contact table, with internal units in each column heading."""
    headers = ['Regulator', 'n', 'Λ [fm⁻¹]'] + [
        name+' ['+unit.replace('^3','³').replace('^5','⁵')+']'
        for name, unit in zip(PARAMETERS, UNITS)]
    body = [[row['regulator_kind'], '—' if row['exponent'] is None else f"{row['exponent']:g}",
             f"{row['cutoff_fm_inverse']:g}",
             *[format(row[key], '.10g') for key in VALUE_COLUMNS]] for row in rows]
    return _html_table(headers, body, 'Final LECs refitted at each cutoff; NOC1/MEC1, dp p²')


def singlet_thresholds_html(rows, caption="np 1S0: threshold parameters calculated from fitted LECs"):
    """Show a,r predictions in fm, with empirical values only for comparison.

    Each row supplies label, regulator_kind, cutoff_fm_inverse, and the
    scattering_length_fm/effective_range_fm obtained from threshold_parameters.
    This renderer neither fits nor substitutes empirical threshold values.
    """
    from effective_range import NP_SINGLET
    body = [[row['label'], row['regulator_kind'], f"{row['cutoff_fm_inverse']:g}",
             f"{row['scattering_length_fm']:.8f}", f"{row['effective_range_fm']:.8f}"]
            for row in rows]
    table = _html_table(('Fit / result', 'Regulator', 'Λ [fm⁻¹]',
                         'Scattering length a [fm]', 'Effective range r [fm]'), body, caption)
    target = NP_SINGLET
    return table + (
        '<p>Empirical comparison: '
        f'a = {target.scattering_length_fm:.3f} ± {target.scattering_length_error_fm:.3f} fm; '
        f'r = {target.effective_range_fm:.2f} ± {target.effective_range_error_fm:.2f} fm. '
        'These values are not constraints in a phase-shift fit.</p>')
