from causaltwin.replay import pick_examples


def test_examples_include_verified_success_uncertainty_and_failure():
    runs = []
    for seed, kind, success in [(1, "DECIDE", True), (2, "UNVERIFIED", True), (3, "DECIDE", False)]:
        runs.append(dict(seed=seed, oracle_feasible=True, rows=[dict(policy="zero_probe_robust", kind=kind,
                                                                  success=success)]))
    examples = pick_examples(runs)
    assert [(x[0], x[1]["seed"]) for x in examples] == [("Successful recommendation", 1),
        ("Uncertain best guess", 2), ("Failed recommendation", 3)]
