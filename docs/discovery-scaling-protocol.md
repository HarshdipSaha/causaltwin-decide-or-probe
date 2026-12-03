# Preregistered numeric discovery scaling protocol

Frozen before executing the benchmark. Run `python scripts/benchmark_discovery.py`
from the repository root using the full requirements environment. The runner
records this file's SHA-256 in `results/discovery_scaling.json`. No adjustment of
data generation, thresholds, or discovery options after observing outcomes.

## Question and scope

Measure the generic numeric discovery component at 9, 25, 50, and 100 sensors,
with seeds 11, 23, and 37 at each size (12 sequential replicates). This is a
synthetic algorithm benchmark, not a claim that the full cooling application
accepts arbitrary 100-sensor equipment configurations or that field-data causal
accuracy matches synthetic accuracy. The fixed site wrapper separately applies
equipment background knowledge; this benchmark never applies that knowledge or
injects ground-truth/self edges.

## Data frozen before outcomes

Each replicate uses a fully observed stationary linear Gaussian VAR(1):
`X[t,j] = 0.5 X[t-1,j] + 0.3 X[t-1,(j-1) mod N] + epsilon[t,j]`.
Noise is independent standard normal from NumPy `default_rng(seed)`. Initialize
the full array at zero; generate rows 1 through 1799, discard the first 300 rows,
and retain exactly 1500 observations. The coefficient matrix spectral radius is
0.8, so the process is stable. Each sensor has one self parent and one cross-sensor
ring parent at lag one. There are no true contemporaneous links, hidden
confounders, interventions, missing samples, measurement errors, or nonlinearities.

## Algorithm frozen before outcomes

Use `causaltwin.discovery.discover_numeric` with analytic Tigramite ParCorr,
PCMCI verbosity 0, and exactly
`run_pcmciplus(tau_min=0, tau_max=1, pc_alpha=0.01)`; all remaining library
options retain installed-version defaults, whose version is recorded. No tuning
or edge injections. Parse same-step `-->` as directed, `o-o`/`x-x` as undirected,
and positive-lag `-->`/`-?>` as directed lag edges, matching the existing engine.
Input validation requires 2--100 unique sensor names, at least 100 rows, and real,
finite, nonconstant numeric signals; no silent column dropping.

## Outcomes and limits

Report cross-sensor lag-one TP/FP/FN, precision `TP/(TP+FP)` and recall
`TP/(TP+FN)` separately from self-lag-one edges. Undefined precision is JSON null,
not one. Ground truth comprises N cross links and N self links. Report the number
of contemporaneous directed edges, undirected adjacencies, and unique false
contemporaneous adjacencies (all are false here). Report completed-replicate mean,
minimum and maximum precision, recall, runtime, and memory by sensor count;
explicitly retain failed/timed-out replicates rather than treating them as scores
of zero or dropping them from completion counts.

Each replicate launches a fresh Python child process with BLAS/OpenMP thread
environment limits all set to one. Run one child at a time. Allow 180 wall-clock
seconds per child, including interpreter/import/data-generation overhead; terminate
and record timeout if exceeded. Record discovery-only seconds and whole-worker
wall seconds separately. Peak resident set size includes imports, arrays, and
discovery allocations of the isolated child; sample RSS every 50 ms and retain
the OS high-water RSS when available (Windows peak working set; Unix ru_maxrss).
For timeouts retain the sampled lower bound; no extrapolation. No memory cap is
enforced. Record errors and tracebacks, platform/CPU/package versions, exact
settings, and measurement details. Save a checkpoint after each replicate.

The parent intervention benchmark can run six workers: schedule these sequential
trials before that load where possible. Record a scheduling note and sampled
host CPU utilization per replicate. Runtime remains machine/load dependent;
single-threaded BLAS and isolated child memory do not imply exclusive CPU access.
