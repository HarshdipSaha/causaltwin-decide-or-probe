"""Whole-experiment, protocol-matched real light-tunnel intervention benchmark."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
import urllib.request
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATASET = 'lt_interventions_standard_v1'
URL = 'https://causalchamber.s3.eu-central-1.amazonaws.com/downloadables/' + DATASET + '.zip'
PUBLISHED_MD5 = '476664d024f88e8b7640998bb5e9ee33'
REFERENCE = 'uniform_reference'
TEST_EXPERIMENTS = tuple('uniform_' + color + '_' + strength for color in ('red', 'green', 'blue') for strength in ('mid', 'strong'))
FEATURES = ('red', 'green', 'blue')
FAMILIES = ('linear', 'quadratic', 'tanh2', 'tanh4')
LIGHT_CONTROLS = tuple('l_' + index for index in ('11', '12', '21', '22', '31', '32'))
FIXED = {'config': 'standard', 'osr_c': 1., 'v_c': 5., 'camera': 0.}
for index in (1, 2):
    FIXED.update({'osr_angle_' + str(index): 1., 'v_angle_' + str(index): 5.})
for index in (1, 2, 3):
    FIXED.update({'diode_ir_' + str(index): 2., 'diode_vis_' + str(index): 1.,
                  't_ir_' + str(index): 3., 't_vis_' + str(index): 3.})
FROZEN_FILES = ('scripts/benchmark_causal_chamber.py', 'tests/test_light_tunnel.py',
                'causaltwin/mechanisms.py', 'docs/external-light-tunnel-protocol.md')


def digest(data):
    return hashlib.sha256(data.replace(b'\r\n', b'\n')).hexdigest()


def verify_frozen_files(root, expected):
    for name, value in expected.items():
        if digest((root / name).read_bytes()) != value:
            raise ValueError('frozen source/protocol differs: ' + name)


def verify_metadata(frame, name, expected_rows=None):
    """Check controls and timing without reading any held-out response values."""
    if name not in (REFERENCE, *TEST_EXPERIMENTS):
        raise ValueError('unknown whole experiment')
    expected_rows = expected_rows if expected_rows is not None else (10000 if name == REFERENCE else 1000)
    if len(frame) != expected_rows:
        raise ValueError('unexpected experiment row count')
    for key, value in FIXED.items():
        if key not in frame or not (frame[key] == value).all():
            raise ValueError('background/sensor configuration differs: ' + key)
    ranges = {key: (0, 85) for key in FEATURES}
    if name != REFERENCE:
        color, strength = name.removeprefix('uniform_').split('_')
        ranges[color] = (86, 170) if strength == 'mid' else (171, 255)
    ranges.update({key: (0, 170) for key in LIGHT_CONTROLS})
    ranges.update({'pol_1': (-15.01, 25.01), 'pol_2': (-15.01, 25.01)})
    for key, (low, high) in ranges.items():
        if key not in frame or not np.isfinite(frame[key]).all() or not frame[key].between(low, high).all():
            raise ValueError('control range differs: ' + key)
    if not np.isfinite(frame[['counter', 'timestamp']].to_numpy()).all():
        raise ValueError('invalid acquisition timing')
    if not (frame.counter.diff().dropna() == 1).all() or not (frame.timestamp.diff().dropna() > 0).all():
        raise ValueError('missing or unordered measurements')
    if not (frame.intervention == 1).all():
        raise ValueError('expected first measurement following each set of commands')
    return {'rows': len(frame), 'control_ranges': {key: [float(frame[key].min()), float(frame[key].max())] for key in ranges},
            'sample_interval_seconds_median': float(frame.timestamp.diff().median()),
            'sample_interval_seconds_min': float(frame.timestamp.diff().min()),
            'fixed_sensor_background_verified': True, 'explicit_settling_wait': False}


def score_predictions(observed, predicted, reference_observed, reference_predicted):
    arrays = [np.asarray(x, float) for x in (observed, predicted, reference_observed, reference_predicted)]
    if any(x.ndim != 1 or not len(x) or not np.isfinite(x).all() for x in arrays):
        raise ValueError('finite one-dimensional response/prediction arrays required')
    y, p, reference_y, reference_p = arrays
    if y.shape != p.shape or reference_y.shape != reference_p.shape:
        raise ValueError('paired prediction dimensions differ')
    actual_shift, predicted_shift = float(y.mean() - reference_y.mean()), float(p.mean() - reference_p.mean())
    error = predicted_shift - actual_shift
    return {'n': len(y), 'observed_mean': float(y.mean()), 'predicted_mean': float(p.mean()),
            'rmse': float(np.sqrt(np.mean((p-y)**2))), 'mae': float(np.mean(np.abs(p-y))),
            'mean_response_error': float((p-y).mean()), 'observed_distribution_shift': actual_shift,
            'predicted_distribution_shift': predicted_shift, 'effect_error': error, 'effect_absolute_error': abs(error)}


def archive(path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, path)
    raw = path.read_bytes()
    if hashlib.md5(raw).hexdigest() != PUBLISHED_MD5:
        raise ValueError('archive differs from official published MD5')
    return zipfile.ZipFile(path), hashlib.sha256(raw).hexdigest()


def read_experiment(zipped, name):
    member = DATASET + '/' + name + '.csv'
    raw = zipped.read(member)
    import io
    return pd.read_csv(io.BytesIO(raw)), hashlib.sha256(raw).hexdigest()


def fit_reference(frame):
    from causaltwin.mechanisms import fit_mechanism
    x, y = frame[list(FEATURES)].to_numpy(float), frame.ir_1.to_numpy(float)
    if not np.isfinite(y).all():
        raise ValueError('nonfinite reference outcome')
    return {'selected_family': fit_mechanism(x, y, families=FAMILIES, min_gain=.02),
            'linear': fit_mechanism(x, y, families=('linear',), min_gain=.02)}, x, y


def write_new(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


def run(mode, archive_path, freeze_path, output):
    started = perf_counter()
    if mode == 'freeze' and freeze_path.exists():
        raise FileExistsError('freeze artifact exists')
    if mode == 'score' and output.exists():
        raise FileExistsError('refusing to overwrite scored evidence')
    frozen = None
    if mode == 'score':
        frozen = json.loads(freeze_path.read_text(encoding='utf-8'))
        verify_frozen_files(ROOT, frozen['source_sha256_lf'])
    zipped, archive_hash = archive(archive_path)
    with zipped:
        reference, reference_hash = read_experiment(zipped, REFERENCE)
        reference_metadata = verify_metadata(reference, REFERENCE)
        models, x, y = fit_reference(reference)
        reports = {name: model.report() for name, model in models.items()}
        if mode == 'freeze':
            # Verify held-out input/background protocol only, never compute test
            # outcome statistics or predictions while freezing.
            metadata, checksums = {}, {REFERENCE: reference_hash}
            for name in TEST_EXPERIMENTS:
                frame, checksums[name] = read_experiment(zipped, name)
                metadata[name] = verify_metadata(frame, name)
            result = {'protocol': 'light-tunnel-rgb-shift-v1', 'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
                      'status': 'Frozen before test scoring; held-out response statistics uninspected.',
                      'reference': REFERENCE, 'reserved_whole_experiments': list(TEST_EXPERIMENTS),
                      'archive_url': URL, 'archive_md5': PUBLISHED_MD5, 'archive_sha256': archive_hash,
                      'csv_sha256': checksums, 'source_sha256_lf': {name: digest((ROOT/name).read_bytes()) for name in FROZEN_FILES},
                      'reference_metadata': reference_metadata, 'heldout_control_metadata': metadata,
                      'reference_only_model_reports': reports,
                      'families': list(FAMILIES), 'min_gain': .02,
                      'provenance': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
                                     'data_license': 'CC BY 4.0', 'generator_license': 'MIT',
                                     'credit': 'Gamella, Peters and Buehlmann (2025), doi:10.1038/s42256-024-00964-x'},
                      'runtime_seconds': perf_counter()-started}
            write_new(freeze_path, result)
            return result
        if archive_hash != frozen['archive_sha256'] or reports != frozen['reference_only_model_reports']:
            raise ValueError('frozen archive or reference fit differs')
        reference_predictions = {name: model.predict(x) for name, model in models.items()}
        reference_predictions['constant_engineering'] = np.full(len(y), y.mean())
        experiments = []
        for name in TEST_EXPERIMENTS:
            frame, raw_hash = read_experiment(zipped, name)
            if raw_hash != frozen['csv_sha256'][name]:
                raise ValueError('held-out experiment checksum differs')
            verify_metadata(frame, name)
            test_x, test_y = frame[list(FEATURES)].to_numpy(float), frame.ir_1.to_numpy(float)
            predictions = {key: model.predict(test_x) for key, model in models.items()}
            predictions['constant_engineering'] = np.full(len(test_y), y.mean())
            experiments.append({'experiment': name, 'features_outside_reference_fraction': float(((test_x<0)|(test_x>85)).any(axis=1).mean()),
                                'methods': {key: score_predictions(test_y, pred, y, reference_predictions[key]) for key, pred in predictions.items()}})
    summary = {key: {'mean_experiment_rmse': float(np.mean([e['methods'][key]['rmse'] for e in experiments])),
                     'mean_effect_absolute_error': float(np.mean([e['methods'][key]['effect_absolute_error'] for e in experiments]))}
               for key in (*models.keys(), 'constant_engineering')}
    result = {'protocol': frozen['protocol'], 'freeze_file': str(freeze_path.relative_to(ROOT)),
              'freeze_sha256_lf': digest(freeze_path.read_bytes()), 'completed_at_utc': datetime.now(timezone.utc).isoformat(),
              'status': 'complete', 'whole_heldout_experiments': len(experiments), 'heldout_measurements': sum(e['methods']['linear']['n'] for e in experiments),
              'reference_training_rows': len(y), 'reference_model_reports': reports, 'experiments': experiments,
              'summary': summary, 'source_sha256_lf': frozen['source_sha256_lf'], 'archive_sha256': archive_hash,
              'provenance': frozen['provenance'], 'runtime_seconds': perf_counter()-started,
              'estimand': 'Observed protocol-matched stochastic RGB distribution-shift response contrast relative to the reference experiment; modeled by difference of predicted experiment means.',
              'limitations': ['Real published hardware measurements, not a newly conducted prospective hardware trial.',
                              'Known randomized control direction and stable nuisance distributions assumed; no causal discovery was performed.',
                              'No explicit settling delay in generator. Effects may include acquisition dynamics, carryover and between-experiment drift.',
                              'All test RGB settings extrapolate outside reference support; reference tuning cannot certify extrapolation.',
                              'Six fixed whole experiments only; descriptive setting-level summaries, no independent-run superiority inference.',
                              'No individualized counterfactual, closed-loop control, cooling transfer, or intervention-safety claim.']}
    verify_frozen_files(ROOT, frozen['source_sha256_lf'])
    write_new(output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('freeze', 'score'), required=True)
    parser.add_argument('--archive', type=Path, default=ROOT/'data/real/lt_interventions_standard_v1.zip')
    parser.add_argument('--freeze', type=Path, default=ROOT/'results/light_tunnel_freeze.json')
    parser.add_argument('--output', type=Path, default=ROOT/'results/light_tunnel_results.json')
    args = parser.parse_args()
    result = run(args.mode, args.archive, args.freeze, args.output)
    print(json.dumps({'mode': args.mode, 'status': result['status'], 'summary': result.get('summary'),
                      'selected': result.get('reference_model_reports', result.get('reference_only_model_reports'))['selected_family']['selected_family']}, indent=2))
