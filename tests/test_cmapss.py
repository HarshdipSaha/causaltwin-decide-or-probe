"""Synthetic trajectories exercise external evaluation without reading held-out data."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


MODULE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "eval_cmapss.py"


def module():
    assert MODULE_PATH.is_file(), "C-MAPSS evaluation implementation is missing"
    spec = importlib.util.spec_from_file_location("eval_cmapss", MODULE_PATH)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def fleet(lengths=(52, 55), offsets=(0, 1000)):
    columns = ["engine_id", "cycle"] + [f"setting_{i}" for i in range(1, 4)] + [f"sensor_{i}" for i in range(1, 22)]
    rows = []
    for engine, (length, offset) in enumerate(zip(lengths, offsets), start=1):
        for cycle in range(1, length + 1):
            rows.append([engine, cycle, 0, 0, 0] + [offset + cycle * i for i in range(1, 22)])
    return pd.DataFrame(rows, columns=columns)


def test_training_labels_use_each_engines_own_lifetime_and_include_thirty():
    m = module()
    endpoints = m.make_endpoints(fleet(), "train")
    first = endpoints.loc[(endpoints.engine_id == 1) & (endpoints.cycle == 20)].iloc[0]
    boundary = endpoints.loc[(endpoints.engine_id == 1) & (endpoints.cycle == 22)].iloc[0]
    assert first.rul == 32 and first.target == 0
    assert boundary.rul == 30 and boundary.target == 1
    assert endpoints.loc[endpoints.engine_id == 1].iloc[-1].rul == 0
    assert len(endpoints) == (52 - 19) + (55 - 19)


def test_windows_do_not_cross_engines_or_include_future_cycles():
    m = module()
    data = fleet()
    endpoints = m.make_endpoints(data, "train")
    features = m.endpoint_features(data, endpoints, data[m.SENSORS].to_numpy())
    first_b = endpoints.index[(endpoints.engine_id == 2) & (endpoints.cycle == 20)][0]
    assert features[first_b, 0] == 20
    assert features[first_b, 1] == 1018  # Mean of cycles 16..20, engine 2.
    altered = data.copy()
    altered.loc[(altered.engine_id == 2) & (altered.cycle > 20), m.SENSORS] += 1e9
    altered_features = m.endpoint_features(altered, endpoints, altered[m.SENSORS].to_numpy())
    np.testing.assert_array_equal(features[first_b], altered_features[first_b])


def test_test_uses_official_endpoint_rul_in_engine_id_order():
    m = module()
    data = fleet(lengths=(25, 24)).sample(frac=1, random_state=7)
    endpoints = m.make_endpoints(data, "test", np.array([30, 31]))
    assert endpoints.cycle.tolist() == [25, 24]
    assert endpoints.rul.tolist() == [30, 31]
    assert endpoints.target.tolist() == [1, 0]
    assert endpoints.engine_key.tolist() == ["FD001/test/1", "FD001/test/2"]


def test_official_split_identity_restarts_ids_but_rejects_engine_overlap():
    m = module()
    train = m.make_endpoints(fleet(), "train")
    test = m.make_endpoints(fleet(lengths=(25, 24)), "test", np.array([30, 31]))
    m.assert_engine_disjoint(train.engine_key, test.engine_key)
    with pytest.raises(ValueError, match="overlap"):
        m.assert_engine_disjoint(train.engine_key, train.engine_key)


def test_invalid_cycles_and_misaligned_test_labels_are_rejected():
    m = module()
    data = fleet()
    with pytest.raises(ValueError, match="cycles"):
        m.make_endpoints(pd.concat([data, data.iloc[[0]]]), "train")
    with pytest.raises(ValueError, match="RUL"):
        m.make_endpoints(data, "test", np.array([30]))
    with pytest.raises(ValueError, match="20"):
        m.make_endpoints(fleet(lengths=(19, 25)), "test", np.array([30, 31]))


def test_early_reference_excludes_later_training_cycles_and_scaler_never_refits():
    m = module()
    data = fleet()
    reference = m.early_reference(data)
    assert len(reference) == 40 and reference.cycle.max() == 20
    residuals = m.SensorResiduals().fit(data)
    initial_mean = residuals.scaler.mean_.copy()
    extreme = data.copy()
    extreme[m.SENSORS] += 1e8
    residuals.transform(extreme)
    np.testing.assert_array_equal(initial_mean, residuals.scaler.mean_)
    altered = data.copy()
    altered.loc[altered.cycle > 20, m.SENSORS] += 1e9
    other = m.SensorResiduals().fit(altered)
    np.testing.assert_array_equal(initial_mean, other.scaler.mean_)
    for left, right in zip(residuals.models, other.models):
        np.testing.assert_array_equal(left.coef_, right.coef_)


def test_identifiers_and_future_lifetimes_cannot_enter_predictive_features():
    m = module()
    data = fleet()
    endpoints = m.make_endpoints(data, "train")
    expected = m.endpoint_features(data, endpoints, data[m.SENSORS].to_numpy())
    changed = endpoints.copy()
    changed["rul"] = -12345
    changed["target"] = 999
    changed["engine_key"] = "secret-future"
    actual = m.endpoint_features(data, changed, data[m.SENSORS].to_numpy())
    np.testing.assert_array_equal(expected, actual)
    assert actual.shape == (len(endpoints), 25)  # age + 21 sensors + 3 settings


def test_metric_report_records_counts_and_fixed_threshold():
    m = module()
    result = m.binary_metrics(np.array([0, 0, 1, 1]), np.array([0.1, 0.6, 0.8, 0.4]))
    assert result["auroc"] == 0.75
    assert result["balanced_accuracy"] == 0.5
    assert result["brier_score"] == pytest.approx(0.1925)
    assert result["confusion"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert result["class_counts"] == {"0": 2, "1": 2}
