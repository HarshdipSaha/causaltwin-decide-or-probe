from types import SimpleNamespace

import pytest

from app import upload_view
from causaltwin import observed


def test_cached_old_analysis_module_is_refreshed_before_rendering(monkeypatch):
    expected={k:{} for k in ['audit','support','readiness','training_rows','withheld_rows','raw_model_kind',
                              'operator_explanation','mechanism_audit']}
    expected['analysis_version']=upload_view.ANALYSIS_VERSION
    refreshed=SimpleNamespace(analyse_logs=lambda frame:expected)
    monkeypatch.setattr(observed,'ANALYSIS_VERSION','old')
    monkeypatch.setattr(upload_view.importlib,'reload',lambda module:refreshed)
    assert upload_view.analyse_current_logs(None) == expected


def test_incomplete_result_contract_is_rejected_instead_of_crashing_view(monkeypatch):
    monkeypatch.setattr(observed,'analyse_logs',lambda frame:{'kind':'DECIDE'})
    with pytest.raises(ValueError,match='still updating'):
        upload_view.analyse_current_logs(None)
