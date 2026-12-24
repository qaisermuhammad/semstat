# Pre-registration: label-free orchestration benchmark

Written 2026-12-11 03:39 UTC (11:39 Asia/Shanghai) before any code for this benchmark
was written or run. Any later change to this design must be listed at the end
of this file with its date and reason, and reported in the paper.

## Question
When the control plane receives only semantic embeddings (no service labels),
does SemFlow's Gaussian-mixture state, and in particular its covariance part
(680 of 765 scalars at K=5, d=16), support better capacity orchestration than
cheaper label-free summaries?

## Setting
- Two tiers: N nodes -> A=10 aggregators -> orchestrator. All label-free methods
  are run as distributed estimators; backhaul is reported per method.
- Requests carry an embedding only. True service labels exist in the simulator
  and are used only by the evaluator and by the labelled upper bound.
- The orchestrator provisions one capacity pool per state component and routes
  each request with its own rule (max posterior for mixtures, nearest centroid
  for k-means).
- Evaluation (compatibility rule): each pool runs one service; in each epoch
  that service is the majority true service among the requests routed to the
  pool. Requests of any other service routed there are incompatible, count as
  dropped (latency = max_latency_ms, SLA violated). Compatible demand is served
  with the unchanged queueing/latency/energy model (EdgeOrchestrationProfile).
  This removes the reward for merging services into one pool.
- Causal: provision from epochs < t, score on epoch t demand.

## Scenarios (40 epochs, change at epoch 20, N in {1,000, 10,000}, 10 seeds each)
S1 Emerging service: 5 services before the change; a 6th service with a new
   random centre appears at epoch 20 with 20% of demand (others rescaled).
S2 Split: at epoch 20 one service (the largest) splits into two sub-services whose
   centres move apart by 3.0 in a random direction, each taking half its weight.
S3 Reweight drift (as in step 1): new Dirichlet mix, means move by 2.0.
Workload families for every scenario: gaussian, student_t (df=3), skew
(per-coordinate log-normal transform, unit variance), submodes (each service is
an equal mixture of 2 Gaussians 1.5 apart).

## Methods (all label-free unless stated); step size 0.5 for every adaptive method
M1 SemFlow, full covariance, K_model = 5
M2 SemFlow, full covariance, K_model = 10
M3 SemFlow, diagonal covariance, K_model = 10      payload K(1+2d)
M4 Online k-means (counts + centroids), K_model = 10, payload K(1+d), same
   k-means++ first-batch init and same step size, nearest-centroid routing
M5 Frozen clustering: k-means (K=10) fitted on the first batch, centroids never
   move, pool sizes follow per-cluster counts (payload K scalars)
M6 Static provisioning: frozen clusters and frozen pool sizes (payload 0)
M7 Labelled upper bound: per-service counts and means from true labels
All payloads at 16 bits/scalar, reported as backhaul up per aggregator x A.

## Metrics
Primary: SLA violation rate averaged over the final window (epochs 30-39).
Secondary: mean latency, drop rate (incl. incompatible), recovery epochs
(first post-change epoch with SLA <= 0.05 and latency <= 50 ms), backhaul bits.

## Decision rules (fixed now)
D1 "Covariances earn their payload" only if M2 has lower primary metric than
   both M3 and M4, with the 95% bootstrap CI (10,000 resamples over seeds) of
   the paired per-seed difference excluding 0, in at least 2 of 3 scenarios for
   the gaussian family. Otherwise the paper states they do not, in this setting.
D2 "Online adaptation matters" only if M2 or M4 beats M5 by the same CI rule in
   S1 and S2.
D3 All results are reported for all 4 families, whatever they show. The
   labelled upper bound M7 is always shown next to the label-free methods.

## Amendments
- 2026-12-11 ~04:05 UTC (disclosure, no design change): before the main run, a
  4-seed pilot of S1/gaussian/N=10,000 (seeds 7000-7003, the same seeds the main run
  uses) was executed to time the code and check for bugs. Only pre-change epochs
  (10-19) were inspected: labelled bound SLA 0.024, other methods 0.067-0.083,
  payloads as specified. No design, method or metric was changed afterwards.
  Implementation detail fixed in code before the run, not a design change: the
  diagonal-covariance variant (M3) is SemFlow with off-diagonal covariance entries
  zeroed after every update and after initialisation.
- 2026-12-11 ~04:15 UTC, written before the main results were opened: the decision
  rules do not say which N they apply to. They are applied separately at
  N=1,000 and N=10,000, and a claim counts as supported only if it holds at both
  (the stricter reading).
- 2026-12-17 (post-registration extension, NOT part of the pre-registered test): after
  the pre-registered results and the post hoc diagnosis, the authors adopted a revised
  SemFlow (diagonal covariance, pools sized by routed shares). It is evaluated in a
  separate run (`results_rev1/label_free_extension/`, `run_label_free.py --set extension`)
  with M2, M3, M4, M5, M7 re-run alongside M8 (revised, K=10), M9 (full covariance with
  routed-share sizing, K=10) and M10 (revised, K=5), same scenarios, families, N and seeds.
  An earlier, incomplete extension run with a different method set (22 of 24 cells, made
  2026-12-17 ~07:08-07:12 UTC) was superseded before its results were analysed; its files
  are kept in `results_rev1/_scratch/partial_extension_2026-12-17/`. Comparisons are made only within that run
  and are reported as exploratory. The pre-registered verdicts D1-D2 are unchanged.
