from causaltwin.boptest_probe import Action, RestrictedCooling, assess, features, pilot_gate, same_prefix


def test_native_overrides_apply_both_activators_and_kelvin_setpoint():
    assert Action(.5, 16.).payload() == {
        "fcu_oveFan_u": .5, "fcu_oveFan_activate": 1,
        "fcu_oveTSup_u": 289.15, "fcu_oveTSup_activate": 1,
    }


def test_a_breach_during_probe_fails_even_when_terminal_temperatures_recover():
    result = assess([26., 28.2, 26., 24.5, 24.4, 24.3], .012)
    assert result["breach"]
    assert not result["success"]
    assert not assess([26., 25., 24.8, 24.5, 24.4, 24.3], .03)["success"]
    assert assess([26., 25., 24.8, 24.5, 24.4, 24.3], .012)["success"]


def test_shared_prefix_checks_all_measurements_used_by_the_controller():
    base = {"time": 0, "zone_c": 24.1, "outdoor_c": 30., "solar": 350.}
    checkpoint = {**base, "time": 900, "zone_c": 24.2}
    assert same_prefix([base, checkpoint], [dict(base), dict(checkpoint)])
    assert not same_prefix([base, checkpoint], [base, {**checkpoint, "zone_c": 24.5}])


def test_pilot_gate_counts_rescues_and_worsenings():
    good = {"success": True, "breach": False, "energy_kwh_m2": .02}
    bad = {"success": False, "breach": False, "energy_kwh_m2": .02}
    pair = {"blind": bad, "reading": good}
    assert pilot_gate([pair, pair])["proceed"]
    assert not pilot_gate([pair, pair, {"blind": good, "reading": bad}])["proceed"]


def test_actuator_faults_limit_achieved_commands_and_airflow_is_the_only_extra_feature():
    class Recorder:
        def advance(self, action):
            return action

    pulse = Action(.55, 18.)
    assert RestrictedCooling(Recorder(), "airflow").advance(pulse) == Action(.34, 18.)
    assert RestrictedCooling(Recorder(), "supply").advance(pulse) == Action(.55, 20.)
    initial = {"zone_c": 26., "outdoor_c": 30., "solar": 400.}
    checkpoint = {"zone_c": 24., "airflow_kg_s": .18}
    assert features(initial).tolist() == [26., 30., 400.]
    assert features(initial, checkpoint, "airflow").tolist() == [26., 30., 400., .18]
