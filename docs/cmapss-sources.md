# C-MAPSS FD001 sources and provenance

Accessed 2026-12-03. Only the original NASA archive was downloaded; no competitor
code or redistributed competitor datasets were used.

- [NASA PCoE repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/),
  entry 6, identifies simulated C-MAPSS turbofan degradation and names NASA Ames
  PCoE as provider. It links the PHM Society archive and requests attribution.
- [NASA Open Data catalog](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data)
  describes the official train/test trajectories and endpoint RUL vector. FD001
  has 100 training and 100 test engines, one operating condition, and HPC
  degradation. The catalog says "License not specified"; this repository keeps
  raw data local and does not redistribute them.
- [NASA-linked PHM Society mirror](https://data.phmsociety.org/nasa/) repeats the
  provider attribution and the same archive download link.
- [Original NASA archive, actually downloaded](https://data.nasa.gov/docs/legacy/CMAPSSData.zip?download=1):
  HTTP 200; 12,425,978 bytes. NASA redirects to a temporary signed NASA S3 URL;
  that expiring URL is deliberately not stored. The stable NASA URL is recorded.
- Dataset citation: A. Saxena and K. Goebel (2008), *Turbofan Engine Degradation
  Simulation Data Set*, NASA Prognostics Data Repository, NASA Ames Research
  Center, Moffett Field, CA. The archive includes `readme.txt` and Saxena,
  Goebel, Simon, and Eklund's *Damage Propagation Modeling for Aircraft Engine
  Run-to-Failure Simulation* (PHM08).

The archive's column description has an apparent terminal sensor-number typo:
there are 26 total columns, comprising engine ID, cycle, three settings, and 21
sensor values. The loader validates this 26-column layout. The early-life
reference is a fixed modeling choice; it does not verify health at any cycle.

## Download failures and resolution

The NASA-linked
[PHM S3 archive](https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip)
returned HTTP 403 `AccessDenied` in this environment. Literal plus, percent-encoded
plus, and space-encoded variants were unavailable. The unparameterized NASA
legacy URL initially timed out. The NASA-attributed
[Zenodo record 15346912](https://zenodo.org/records/15346912) was considered as an
archival fallback, but its API and file download returned HTTP 403 traffic
restrictions. No bytes from Zenodo were used. Adding `?download=1` to the official
NASA legacy URL resolved access, so no mirror substitution was needed.

## SHA-256 of downloaded bytes

These values were calculated locally from the successful original NASA download.
The evaluator rejects mismatched files. Raw files are in ignored
`data/real/cmapss/` and must not be staged.

| File | SHA-256 |
| --- | --- |
| `CMAPSSData.zip` | `74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f` |
| `train_FD001.txt` | `963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8` |
| `test_FD001.txt` | `3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851` |
| `RUL_FD001.txt` | `a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca` |
| `readme.txt` | `4f5270554b775c67e73aff383c5436fd329d6e4cc3d3a116913276fae511269b` |

This benchmark evaluates proximity to simulated failure on an external dataset.
It does not validate real hardware, maintenance interventions, causal mechanisms,
or CausalTwin's counterfactual planner. See the [frozen protocol](cmapss-protocol.md).
