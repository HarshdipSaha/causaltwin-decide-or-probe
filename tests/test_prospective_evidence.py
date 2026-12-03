"""Audit published evidence against raw observations and frozen protocols."""
import hashlib
import json
from pathlib import Path

import pytest

from causaltwin.bench import paired_ci

ROOT = Path(__file__).resolve().parent.parent


def read(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def assert_frozen_text_hash(payload, expected):
    """Check authored text against its original hash across Git LF/CRLF checkouts.

    Historical protocols were frozen as LF and CSV exports as CRLF. Keep those
    hashes unchanged and try only exact bytes and their newline equivalents.
    Never use this helper for archives, raw datasets or other binary evidence.
    Spaces, values, encoding, ordering and the presence of a final newline remain
    significant; this is not a semantic or whitespace-normalizing comparison.
    """
    lf = payload.replace(b'\r\n', b'\n')
    variants = [payload, lf, lf.replace(b'\n', b'\r\n')]
    assert expected in {hashlib.sha256(candidate).hexdigest() for candidate in variants}


@pytest.mark.parametrize('original,checkout', [
    (b'protocol\nclaim\n', b'protocol\r\nclaim\r\n'),
    (b'seed,risk\r\n1,0.2\r\n', b'seed,risk\n1,0.2\n'),
])
def test_frozen_text_verification_accepts_git_newline_conversion_only(original, checkout):
    expected = hashlib.sha256(original).hexdigest()
    assert_frozen_text_hash(checkout, expected)
    with pytest.raises(AssertionError):
        assert_frozen_text_hash(checkout.replace(b'claim', b'claims').replace(b'0.2', b'0.3'), expected)
    with pytest.raises(AssertionError):
        assert_frozen_text_hash(checkout + b' ', expected)


def test_adjusted_interval_is_wider_without_changing_pairs_or_mean():
    results = [dict(seed=i, oracle_feasible=True, rows=[dict(policy="a", p_fail=i / 10),
                                                       dict(policy="b", p_fail=0.3)]) for i in range(8)]
    ordinary = paired_ci(results, "a", "b", "p_fail")
    adjusted = paired_ci(results, "a", "b", "p_fail", confidence=.975)
    assert adjusted["n"] == ordinary["n"] == 8
    assert adjusted["mean"] == ordinary["mean"]
    assert adjusted["lo"] <= ordinary["lo"] < ordinary["hi"] <= adjusted["hi"]
    with pytest.raises(ValueError):
        paired_ci(results, "a", "b", "p_fail", confidence=1)


@pytest.mark.parametrize("stem,raw", [("confirmation", "confirmation_500-699.json"),
                                      ("live_notes", "live_notes_700-723.json")])
def test_published_outcomes_and_matched_observations_agree_with_raw_cases(stem, raw):
    if not (ROOT / "results" / raw).exists():
        pytest.skip("Prospective run has not finished")
    results, report = read(raw), read(stem + "_summary.json")
    eligible = [r for r in results if not r.get("skipped") and r["oracle_feasible"]]
    assert report["counts"]["eligible"] == len(eligible)
    assert report["counts"]["seeds"] == len(results)
    for policy, s in report["summary"].items():
        rows = [row for r in eligible for row in r["rows"] if row["policy"] == policy and "error" not in row]
        assert s["n"] == len(rows)
        assert round(s["success"] * s["n"]) == sum(row["success"] for row in rows)
        assert round(s["harm"] * s["n"]) == sum(row["harm"] for row in rows)
    if stem == "confirmation":
        assert report["primary_interval_confidence"] == .975
        assert len(report["primary_risk_comparisons"]) == 2
        for r in eligible:
            policies = {row["policy"]: row for row in r["rows"]}
            dop, matched = policies["dop"], policies["matched_map_probes"]
            for key in ["applied_probes", "probe_min", "probe_cost", "failed_probe"]:
                assert dop[key] == matched[key]


def test_live_completion_accounting_uses_fresh_responses():
    if not (ROOT / "results/live_notes_summary.json").exists():
        pytest.skip("Live run has not finished")
    report, raw = read("live_notes_summary.json"), read("live_notes_700-723.json")
    assert report["api_stats"]["cache_hits"] == sum(r["api_stats"]["cache_hits"] for r in raw) == 0
    for provider in ["groq", "jev"]:
        count = sum(r["api_stats"][provider + "_calls"] for r in raw)
        if provider == "jev":
            count += report["guard"]["fresh_completions"]
        assert report["api_stats"][provider + "_calls"] == count > 0


def test_external_predictions_and_protocol_hashes_match_published_evidence():
    for name in ["cmapss_external.json", "discovery_scaling.json"]:
        if not (ROOT / "results" / name).exists():
            pytest.skip("External studies have not finished")
        report = read(name)
        assert_frozen_text_hash((ROOT / Path(report["protocol"].replace('\\', '/'))).read_bytes(), report["protocol_sha256"])
    nasa = read("cmapss_external.json")
    assert_frozen_text_hash((ROOT / Path(nasa["predictions"]["file"].replace('\\', '/'))).read_bytes(), nasa["predictions"]["sha256"])
    assert nasa["samples"]["engine_overlap"] == 0
    assert nasa["samples"]["test_endpoints"] == nasa["samples"]["test_engines"] == 100
