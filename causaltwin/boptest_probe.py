"""Matched reading evaluation on an independent BOPTEST building emulator."""
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
from urllib.request import Request, urlopen

import numpy as np

ZONE = "zon_reaTRooAir_y"
OUTDOOR = "zon_weaSta_reaWeaTDryBul_y"
SOLAR = "zon_weaSta_reaWeaHGloHor_y"
FLOW = "fcu_reaFloSup_y"
FAN = "fcu_oveFan"
SUPPLY = "fcu_oveTSup"
QUARTER = 900
DAY = 86400
ENERGY_CAP = .028


@dataclass(frozen=True)
class Action:
    fan: float
    supply_c: float

    def payload(self):
        supply_k = self.supply_c + 273.15
        if not (0 <= self.fan <= 1 and 285.15 <= supply_k <= 313.15):
            raise ValueError("Action falls outside documented BESTEST Air limits.")
        return {f"{FAN}_u": self.fan, f"{FAN}_activate": 1,
                f"{SUPPLY}_u": supply_k, f"{SUPPLY}_activate": 1}


PAUSE = Action(0., 24.)
PULSE = Action(.35, 18.)
MENU = (Action(.25, 15.), Action(.68, 16.))


class RestrictedCooling:
    """Apply a declared, exogenous actuator limit outside the native emulator."""

    def __init__(self, client, restriction):
        if restriction not in ("airflow", "supply"):
            raise ValueError("Unknown actuator restriction.")
        self.client = client
        self.restriction = restriction

    def __getattr__(self, name):
        return getattr(self.client, name)

    def advance(self, command):
        if self.restriction == "airflow":
            achieved = Action(min(command.fan, .34), command.supply_c)
        else:
            achieved = Action(command.fan, max(command.supply_c, 20.))
        return self.client.advance(achieved)


class Boptest:
    def __init__(self, url, timeout=60, ssl_context=None):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.ssl_context = ssl_context
        self.test_id = None

    def request(self, method, path, data=None):
        raw = None if data is None else json.dumps(data, allow_nan=False).encode("utf-8")
        req = Request(self.url + path, data=raw, method=method, headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=self.timeout, context=self.ssl_context) as response:
            result = json.load(response)
        if isinstance(result, dict) and "status" in result and result["status"] != 200:
            raise RuntimeError(f"BOPTEST {path.split('/')[1]} failed: {result.get('message')}")
        return result.get("payload", result) if isinstance(result, dict) else result

    @contextmanager
    def session(self):
        result = self.request("POST", "/testcases/bestest_air/select")
        self.test_id = result["testid"]
        try:
            yield self
        finally:
            try:
                self.call("PUT", "stop", {})
            finally:
                self.test_id = None

    def call(self, method, endpoint, data=None):
        if self.test_id is None:
            raise RuntimeError("BOPTEST session is not open.")
        return self.request(method, f"/{endpoint}/{self.test_id}", data)

    def metadata(self):
        inputs = self.call("GET", "inputs")
        measurements = self.call("GET", "measurements")
        required = {ZONE: "K", OUTDOOR: "K", SOLAR: "W/m2"}
        if any(key not in inputs for key in PULSE.payload()) or not required.keys() <= measurements.keys():
            raise ValueError("BESTEST Air actuator or measurement metadata is missing.")
        if any(measurements[key].get("Unit") != unit for key, unit in required.items()):
            raise ValueError("Unexpected measurement units in BESTEST Air.")
        return {"version": self.call("GET", "version")["version"],
                "name": self.call("GET", "name")["name"],
                "inputs": {k: inputs[k] for k in PULSE.payload()},
                "measurements": {k: measurements[k] for k in required}}

    def initialize(self, start):
        return self.call("PUT", "initialize", {"start_time": start, "warmup_period": 3 * DAY})

    def step(self, seconds):
        self.call("PUT", "step", {"step": seconds})

    def advance(self, action):
        return observation(self.call("POST", "advance", action.payload()))

    def energy(self):
        return float(self.call("GET", "kpi")["ener_tot"])


def observation(result):
    read = {"time": float(result["time"]), "zone_c": float(result[ZONE]) - 273.15,
            "outdoor_c": float(result[OUTDOOR]) - 273.15, "solar": float(result[SOLAR])}
    if FLOW in result:
        read["airflow_kg_s"] = float(result[FLOW])
    if not all(math.isfinite(value) for value in read.values()):
        raise ValueError("Nonfinite BESTEST Air measurement.")
    return read


def same_prefix(left, right):
    return len(left) == len(right) and all(
        a.keys() == b.keys() and all(math.isclose(a[k], b[k], rel_tol=0., abs_tol=1e-5) for k in a)
        for a, b in zip(left, right)
    )


def assess(temperatures, energy):
    if not math.isfinite(energy) or energy < -1e-8 or not all(map(math.isfinite, temperatures)):
        raise ValueError("Invalid thermal or energy outcome.")
    if len(temperatures) != 6:
        raise ValueError("Expected start plus five 15-minute samples.")
    breach = min(temperatures) < 20 or max(temperatures) > 28
    success = all(22 <= t <= 25 for t in temperatures[-2:]) and energy <= ENERGY_CAP and not breach
    discomfort = .25 * sum(max(22 - t, t - 25, 0.) for t in temperatures[1:])
    return {"success": success, "breach": breach, "energy_kwh_m2": max(0., energy),
            "discomfort_degree_hours": discomfort}


def run_branch(client, day, choose=None, engineering=False, *, interruption=3600, pulse=PULSE, menu=MENU):
    """Reset one branch. The selector receives only the two checkpoint readings."""
    decision_time = day * DAY + 11 * 3600
    start = decision_time - interruption
    client.initialize(start)
    client.step(interruption)
    initial = client.advance(PAUSE)
    if initial["time"] != decision_time:
        raise RuntimeError("Unexpected interruption interval.")
    energy_before = client.energy()
    client.step(QUARTER)
    readings = [initial]
    if engineering:
        actions = []
        for _ in range(5):
            action = int(readings[-1]["zone_c"] > 25.)
            actions.append(action)
            readings.append(client.advance(menu[action]))
    else:
        readings.append(client.advance(pulse))
        action = choose(initial, readings[-1])
        actions = ["pulse", *([action] * 4)]
        for _ in range(4):
            readings.append(client.advance(menu[action]))
    if any(b["time"] - a["time"] != QUARTER for a, b in zip(readings, readings[1:])):
        raise RuntimeError("Unexpected BOPTEST clock advance.")
    outcome = assess([row["zone_c"] for row in readings], client.energy() - energy_before)
    return {"readings": readings, "actions": actions, **outcome}


def features(initial, checkpoint=None, sensor="temperature"):
    data = [initial["zone_c"], initial["outdoor_c"], initial["solar"]]
    if checkpoint is not None:
        data.append(checkpoint["zone_c"] - initial["zone_c"] if sensor == "temperature"
                    else checkpoint["airflow_kg_s"])
    return np.array(data, dtype=float)


def branch_loss(row):
    # Failure and breach are separate penalties. Continuous losses break ties.
    return (float(not row["success"]) + 2 * row["breach"]
            + .03 * row["discomfort_degree_hours"] + .03 * row["energy_kwh_m2"] / ENERGY_CAP)


def fit_policy(records, with_reading, sensor="temperature"):
    matrix, targets = [], []
    for row in records:
        left, right = row["branches"]
        initial, checkpoint = left["readings"][:2]
        matrix.append(features(initial, checkpoint if with_reading else None, sensor))
        targets.append([branch_loss(left), branch_loss(right)])
    matrix, targets = np.asarray(matrix), np.asarray(targets)
    center = matrix.mean(0)
    scale = np.maximum(matrix.std(0), [0.05, 0.05, 1., .05][:matrix.shape[1]])
    X = (matrix - center) / scale
    means = targets.mean(0)
    slopes = np.linalg.solve(X.T @ X + np.eye(X.shape[1]), X.T @ (targets - means))
    return {"mean": means.tolist(), "center": center.tolist(), "scale": scale.tolist(),
            "slopes": slopes.tolist(), "with_reading": with_reading, "sensor": sensor}


def select(policy, initial, checkpoint):
    X = features(initial, checkpoint if policy["with_reading"] else None, policy["sensor"])
    costs = np.asarray(policy["mean"]) + ((X - policy["center"]) / policy["scale"]) @ policy["slopes"]
    return int(costs.argmin())


def pilot_gate(pairs, errors=0):
    rescued = sum(p["reading"]["success"] and not p["blind"]["success"] for p in pairs)
    worsened = sum(p["blind"]["success"] and not p["reading"]["success"] for p in pairs)
    excess_breaches = sum(p["reading"]["breach"] - p["blind"]["breach"] for p in pairs)
    energy_delta = sum(p["reading"]["energy_kwh_m2"] - p["blind"]["energy_kwh_m2"] for p in pairs)
    return {"proceed": not errors and rescued - worsened >= 2 and excess_breaches <= 0 and energy_delta <= 1e-9,
            "rescued": rescued, "worsened": worsened, "excess_breaches": excess_breaches,
            "total_energy_difference_kwh_m2": energy_delta, "errors": errors}
