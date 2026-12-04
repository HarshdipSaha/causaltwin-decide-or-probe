"""Execute the released BESTEST Air FMU without the hosted BOPTEST API."""
from contextlib import contextmanager
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .boptest_probe import DAY, FLOW, OUTDOOR, SOLAR, ZONE, PULSE, observation

POWER = ("fcu_reaPCoo_y", "fcu_reaPFan_y", "fcu_reaPHea_y")
RELEASE = "ibpsa/project1-boptest v0.9.0"
FLOOR_M2 = 48.
ENERGY_STEP = 60


class LocalBoptest:
    def __init__(self, archive, expected_hash):
        self.archive = Path(archive)
        self.sha256 = hashlib.sha256(self.archive.read_bytes()).hexdigest()
        if self.sha256 != expected_hash:
            raise ValueError("FMU does not match the supplied release checksum.")
        self.model = None
        self.interval = 900

    @contextmanager
    def session(self):
        import fmpy
        from fmpy import read_model_description

        self.description = read_model_description(self.archive)
        if self.description.coSimulation is None:
            raise ValueError("The released FMU does not support FMI co-simulation.")
        self.runtime_version = fmpy.__version__
        self.variables = {var.name: var for var in self.description.modelVariables}
        expected = {ZONE, OUTDOOR, SOLAR, FLOW, *POWER, *PULSE.payload()}
        if not expected <= self.variables.keys():
            raise ValueError(f"BESTEST Air FMU missing expected points: {expected - self.variables.keys()}")
        # Validate archive paths before expanding the pinned third-party artifact.
        with ZipFile(self.archive) as source:
            if any(Path(name).is_absolute() or ".." in Path(name).parts or "\\" in name
                   for name in source.namelist()):
                raise ValueError("Unexpected path in FMU archive.")
            with TemporaryDirectory(prefix="bestest-air-") as directory:
                source.extractall(directory)
                self.directory = directory
                try:
                    yield self
                finally:
                    self._close_model()

    def _close_model(self):
        if self.model is not None:
            try:
                self.model.terminate()
            finally:
                self.model.freeInstance()
                self.model = None

    def metadata(self):
        return {
            "name": "bestest_air", "version": RELEASE, "runtime": f"FMPy {self.runtime_version}",
            "fmu_sha256": self.sha256, "energy_method": "60 s right endpoint power integral",
            "communication_step_s": ENERGY_STEP,
        }

    def initialize(self, start):
        from fmpy.fmi2 import FMU2Slave

        self._close_model()
        definition = self.description.coSimulation
        self.model = FMU2Slave(guid=self.description.guid, unzipDirectory=self.directory,
                               modelIdentifier=definition.modelIdentifier, instanceName="bestest_air")
        self.model.instantiate()
        self.time = start - 3 * DAY
        self.model.setupExperiment(startTime=self.time)
        self.model.enterInitializationMode()
        self.model.exitInitializationMode()
        self.energy_used = 0.
        while self.time < start:
            self._step(min(900, start - self.time), count_energy=False)
        return self._observe()

    def step(self, seconds):
        if not isinstance(seconds, int) or seconds < 1:
            raise ValueError("Expected a positive integer step.")
        self.interval = seconds

    def _step(self, dt, count_energy):
        self.model.doStep(currentCommunicationPoint=self.time, communicationStepSize=dt)
        self.time += dt
        if count_energy:
            # The FMU's own KPI map classifies these as electricity and gas.
            self.energy_used += sum(self._read(POWER)) * dt / 3_600_000 / FLOOR_M2

    def _read(self, names):
        return self.model.getReal([self.variables[name].valueReference for name in names])

    def _observe(self):
        names = (ZONE, OUTDOOR, SOLAR, FLOW)
        return observation({"time": self.time, **dict(zip(names, self._read(names)))})

    def advance(self, action):
        real, boolean = [], []
        for key, value in action.payload().items():
            var = self.variables[key]
            if var.type == "Real":
                real.append((var.valueReference, value))
            elif var.type == "Boolean":
                boolean.append((var.valueReference, bool(value)))
            else:
                raise ValueError(f"Unexpected type {var.type} for {key}.")
        if real:
            self.model.setReal(*zip(*real))
        if boolean:
            self.model.setBoolean(*zip(*boolean))
        until = self.time + self.interval
        while self.time < until:
            self._step(min(ENERGY_STEP, until - self.time), count_energy=True)
        return self._observe()

    def energy(self):
        return self.energy_used
