#!/bin/bash
# Experiments on fresh dev seeds 1032-1099 (not used for any earlier tuning). Waits for the baseline run first.
cd "$(dirname "$0")/.."
until grep -q "feasible+ok" results/dev_v0.log 2>/dev/null; do sleep 15; done
P=oracle,single_random,single_map_probes,zero_probe_robust,dop
run() { name=$1; shift; ./.venv/Scripts/python -m causaltwin.bench --seeds 1032-1099 --jobs 6 --policies $P --cfg "$1" --out results/dev_$name.json > results/dev_$name.log 2>&1; }
run E1 "ar_lik=1"
run E2 "ar_lik=1,probe_temper=0.5"
run E3 "ar_lik=1,min_evsi=0"
run E4 "ar_lik=1,min_evsi=0,margin=0.25"
run E5 "margin=0.25"
echo done > results/dev_grid.done
