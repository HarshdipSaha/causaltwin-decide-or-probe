from importlib import util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def benchmark():
    path = Path(__file__).resolve().parents[1] / 'scripts/benchmark_causal_chamber.py'
    assert path.exists(), 'hardware benchmark is missing'
    spec = util.spec_from_file_location('light_tunnel_benchmark', path)
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def metadata(module, name, n=3):
    data = {key: np.repeat(value, n) for key, value in module.FIXED.items()}
    data.update(timestamp=np.arange(n, dtype=float), counter=np.arange(n), intervention=np.ones(n),
                red=np.zeros(n), green=np.zeros(n), blue=np.zeros(n), pol_1=np.zeros(n), pol_2=np.zeros(n))
    data.update({key: np.zeros(n) for key in module.LIGHT_CONTROLS})
    if name != 'uniform_reference':
        channel, strength = name.removeprefix('uniform_').split('_')
        data[channel] = np.repeat(100 if strength == 'mid' else 200, n)
    return pd.DataFrame(data)


def test_whole_experiment_split_and_metadata_match_the_published_protocol():
    m = benchmark()
    assert len(m.TEST_EXPERIMENTS) == 6
    assert m.REFERENCE not in m.TEST_EXPERIMENTS
    for name in (m.REFERENCE, *m.TEST_EXPERIMENTS):
        report = m.verify_metadata(metadata(m, name), name, expected_rows=3)
        assert report['rows'] == 3
    changed = metadata(m, 'uniform_red_mid')
    changed['t_ir_1'] = 0
    with pytest.raises(ValueError, match='background|sensor'):
        m.verify_metadata(changed, 'uniform_red_mid', expected_rows=3)
    wrong = metadata(m, 'uniform_red_mid')
    wrong['red'] = 200
    with pytest.raises(ValueError, match='range'):
        m.verify_metadata(wrong, 'uniform_red_mid', expected_rows=3)


def test_intervention_contrast_uses_both_predicted_settings_and_retains_adverse_error():
    m = benchmark()
    metrics = m.score_predictions(np.array([22., 22.]), np.array([20., 20.]),
                                  np.array([10., 10.]), np.array([7., 7.]))
    assert metrics['observed_distribution_shift'] == 12
    assert metrics['predicted_distribution_shift'] == 13
    assert metrics['effect_error'] == 1
    assert metrics['rmse'] == 2


def test_constant_engineering_baseline_predicts_no_shift():
    m = benchmark()
    metrics = m.score_predictions(np.array([20., 22.]), np.array([10., 10.]),
                                  np.array([9., 11.]), np.array([10., 10.]))
    assert metrics['predicted_distribution_shift'] == 0
    assert metrics['effect_absolute_error'] == 11


def test_freeze_hash_check_rejects_changed_protocol_and_accepts_checkout_newlines(tmp_path):
    m = benchmark()
    file = tmp_path / 'protocol.md'
    file.write_bytes(b'fixed\nprotocol\n')
    expected = m.digest(file.read_bytes())
    file.write_bytes(b'fixed\r\nprotocol\r\n')
    m.verify_frozen_files(tmp_path, {'protocol.md': expected})
    file.write_bytes(b'changed\nprotocol\n')
    with pytest.raises(ValueError, match='frozen'):
        m.verify_frozen_files(tmp_path, {'protocol.md': expected})
