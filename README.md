# SemFlow: Label-Free Distributional Control State for Two-Tier 6G Edge Orchestration

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

SemFlow is a compact control state for edge orchestration when requests carry a
semantic embedding but **no service label**. It summarises how demand is spread
across services as a diagonal-covariance Gaussian mixture, estimated by online
expectation-maximisation (EM) across a two-tier network of edge aggregators and a
central orchestrator, and sizes capacity pools from that summary.

This repository contains the simulator, all experiments, the raw results, the figure
scripts, a pre-registered benchmark protocol, and a script that recomputes every
reported number from the raw files. All experiments are simulation-based and use
synthetic workloads only.

## Method in brief

- **Two tiers.** `N` edge nodes send request embeddings to `A` edge aggregators.
  Each aggregator computes local online-EM sufficient statistics; the orchestrator
  sums them and updates the mixture. The result is identical to a centralised update
  (verified in `tests/test_two_tier.py`).
- **Traffic.** Aggregator-to-orchestrator traffic per epoch is `A*K*(2d+2)*b` bits
  (`K` components, embedding dimension `d`, `b` bits per scalar), independent of `N`.
  Node-to-aggregator traffic is `N*d*b` bits, as for any embedding-based method.
- **Pool sizing by routed shares.** Each component's pool is sized by the share of
  requests actually routed to it under the updated model; aggregators report these
  counts in a second `K`-scalar message.
- **Decentralised variant.** Aggregators on a physical graph can replace the
  orchestrator sum by gossip averaging with Metropolis weights.

## Main findings

- When service labels are available, per-service counts forwarded by aggregators are
  cheaper than SemFlow and at least as accurate.
- In the pre-registered label-free benchmark, full covariance matrices did not pay
  for their larger payload.
- SemFlow matches or beats online k-means on near-Gaussian and two-mode embeddings;
  online k-means is more accurate on heavy-tailed or skewed embeddings, at half the
  backhaul.
- No tested defence stops in-distribution poisoning of the reports.
- All results come from simulation; no packet-level or testbed validation is claimed.

## Repository layout

```
src/semflow/            library: mixture estimator, two-tier model, label-free methods,
                        baselines, consensus (gossip), workload generator, evaluators
run_*.py                experiment drivers (write to results_rev1/)
scripts/                statistical analysis, timing measurements, number reproduction
generate_graphs_rev1.py result figures (writes figures_rev1/*.pdf)
figures_rev1/           result figures; TikZ sources of the two architecture diagrams
results_rev1/           raw per-trial results and summaries
tests/                  unit tests
PREREGISTRATION_label_free.md   pre-registered benchmark protocol with logged amendments
```

## Installation

Python 3.10 or later.

```bash
git clone https://github.com/qaisermuhammad/semstat.git
cd semstat
pip install -r requirements.txt        # or: conda env create -f environment.yml
python -m pytest                       # 20 tests
```

## Reproducing the experiments

All drivers write raw per-trial CSV files under `results_rev1/`. The full suite takes
several hours on a desktop CPU; the raw results are included, so figures and numbers
can be regenerated without re-running the simulations.

| Command | Experiment | Output |
|---|---|---|
| `python run_rev1.py --only traffic` | control traffic on each tier versus `N` | `results_rev1/rev_traffic_two_tier.csv` |
| `python run_rev1.py --variant revised` | labelled setting, drift, reward gap, number of components `K`, corrupted reports | `results_rev1/revised_method/` |
| `python run_label_free.py` | pre-registered label-free benchmark (4 distributions x 3 change scenarios) | `results_rev1/label_free/` |
| `python run_label_free.py --set extension` | extension run adding SemFlow with routed-share sizing (after the pre-registered run) | `results_rev1/label_free_extension/` |
| `python scripts/analyse_label_free.py` | paired bootstrap tests and pre-registered decision rules | `results_rev1/label_free/` |
| `python scripts/analyse_label_free_extension.py` | the same for the extension run | `results_rev1/label_free_extension/` |
| `python scripts/posthoc_label_free.py` | post-hoc diagnosis: mixture weights versus routed shares | `results_rev1/label_free_posthoc/` |
| `python run_approx_error.py` | approximation error by within-service distribution | `results_rev1/rev_approx_error_raw.csv` |
| `python run_topology_rev.py 10` (all six graphs) | decentralised aggregation on physical graphs | `results_rev1/topology_physical_v2/` |
| `python run_embed_d.py d` (also `noise`, `misalign`) | embedding dimension, encoder noise, encoder misalignment | `results_rev1/embedding_d/` |
| `python run_embed_align.py 30` (also `0 60 90 haar`) | large misalignment and anchor-based re-alignment | `results_rev1/embedding_align/` |
| `python scripts/timing_compute.py` | update time per epoch | `results_rev1/rev_compute_timing.csv` |
| `python scripts/timing_routed_counts.py` | time of the routed-count pass | `results_rev1/rev_compute_timing_routed.csv` |
| `python scripts/check_routing_timing.py --scen S1 --N 1000` | routed counts with the updated versus the broadcast model | `results_rev1/routing_timing/` |
| `python scripts/analyse_routing_timing.py` | summary of the routing check | `results_rev1/routing_timing_summary.csv` |
| `python generate_graphs_rev1.py` | all result figures | `figures_rev1/*.pdf` |
| `python scripts/reproduce_numbers.py` | every reported number, recomputed from the raw files | printed to the console |

`run_rev1.py --variant submitted` and the `v1` defaults in the library reproduce an
earlier configuration of the estimator (full covariances, pools sized by mixture
weights); they are kept for comparison.

The two architecture diagrams are TikZ sources:
`pdflatex figures_rev1/fig_architecture_two_tier.tex` and
`pdflatex figures_rev1/fig_links_comparison.tex`.

## Pre-registration

The label-free benchmark was specified in `PREREGISTRATION_label_free.md` before any
of its code was written or run; later changes are logged at the end of that file with
their dates and reasons. A frozen copy is in `results_rev1/`. Analyses that were not
pre-registered are labelled as post-hoc or exploratory in the scripts.

## Citation

If you use this code, please cite:

```bibtex
@misc{rehman2026semflow,
  title        = {SemFlow: Label-Free Distributional Control State for Two-Tier
                  6G Edge Orchestration},
  author       = {Abdur Rehman, Qaiser Muhammad and Li, Mingchu and Haider, Irfan
                  and Riaz, Rubina and Khan, Naimat Ullah},
  year         = {2026},
  howpublished = {\url{https://github.com/qaisermuhammad/semstat}}
}
```

## License

Released under the MIT License; see [LICENSE](LICENSE).

## Contact

Qaiser Muhammad Abdur Rehman (qaisermuhammad@hotmail.com)
