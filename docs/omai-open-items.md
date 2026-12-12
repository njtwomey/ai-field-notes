# What the AI Field Notes still needs from omai

Date: 2026-12-12. Site on omai-engine, omai-render and omai-meta **0.1.15**.

This list holds only open items, as `docs/omai-catalogue-response.md` asked. It replaces `docs/omai-catalogue.md` as the
working list; everything the site adopted from 0.1.15 is gone from it. Each entry gives a bold name, the heading or ID
it has in `OMAI_ENGINE_GAPS.md` (the full sketch and evidence are there), and an expected output. "Expected (from the
definition)" marks an output derived from the method's definition because the gaps file records none; "none recorded"
says plainly that neither the gaps file nor the site has a number to check against. Paths are relative to the site
repository root; the probe scripts named are in `.scratch/omai-0.1.15/probes/`. Sections run in priority order: wrong
results first, then options the site needs, speed, methods still hand-written on the site, and the aifn-migration
requests (§5 of the catalogue) rechecked against 0.1.15. Section 6 lists what 0.1.15 already covers, so it can be
ticked.

## 1. Wrong results

Each entry: input, expected, got, and the site code that works around it.

**sparsePca orders components by deflated variance** (`dimensionality-reduction-1`, the 0.1.15 "sparsePca component
order" fix)

- Input: `sparsePca.with({ nComponents: 2, alpha: 0.81 }).fit({ x })`, x the 500 × 8 rows
  `3 a_j z₁ + 2 b_j z₂ + 0.5 e_j` with a = [1, 0.85, 0.7, 0.55, 0.4, 0.25, 0.1, 0], b = [0, 0, 0, 0.2, 0.4, 0.6, 0.8,
  1], z and e standard normal from `keyFromPath(0, 'graded-factors', 0, 1 | 2)` (`gradedFactors(0)`).
- Expected: the first component has the larger own variance vᵀSv (unit v, S with divisor n).
- Got: own variances [10.420, 10.831], out of order. `explainedVariance` is [10.441, 9.212]: component 2 is measured
  after projecting out component 1, and the sort uses that. Every other α in 0..0.95 on this and the
  Zou-Hastie-Tibshirani data comes back in order (probe `sparse-pca.ts`).
- Workaround:
  `content/notes/part-5-learning-paradigms/unsupervised-learning/dimensionality-reduction/sparse-principal-component-analysis/SparsePcaPath.tsx`
  re-sorts by vᵀSv.

**projectSimplex is wrong at ties** (`online-convex-optimisation-1`)

- Input: `projectSimplex([0.5416666666666666, 0.7916666666666666, 0.16666666666666666])`.
- Expected: [0.375, 0.625, 0] (threshold τ = 1/6; the third entry ties with τ).
- Got: [0.2917, 0.5417, 0], which sums to 0.833. `simplexThreshold` counts k with `> 0` on float noise while the mask
  uses `v − τ > 0`. OGD with `start: 'project'` from the centre (thirds) hits such ties often: 31 of 108 online mirror
  descent settings leave the simplex, against 2 of 108 with the site's wrapper (probes `d1-simplex.ts`,
  `d1-omd-sums.ts`).
- Workaround:
  `content/notes/part-5-learning-paradigms/online-learning/online-convex-optimisation/online-mirror-descent/omd.stage.ts`
  wraps the plays itself.

**robustPcaAlgorithm 'alm' stops at a feasible non-minimiser** (`dimensionality-reduction-1`, principal component
pursuit)

- Input: M = [[1, 1, 7], [1, 1, 1], [1, 1, 1]], λ = 1/√3, default solver `'alm'`.
- Expected: L = all ones, S = 6 at (1, 3), objective (nuclear norm of L) + λ‖S‖₁ = 3 + 6λ = 6.4641 (the site's ADMM
  reaches it to four decimals in 38 iterations).
- Got: stops after 4 steps on primal residual 5.9e-17 with L₁₃ = 1.4287, objective 6.6453. Wanted: stop on the primal
  residual and the change in S (Boyd's dual residual) together. On the 288 × 40 video clip the ALM L differs from the
  site's by 1e-4 to 1e-2 relative (probes `d1-rpca.ts`, `d1-rpca-worked.ts`). The `'admm'` solver's speed is in §2.
- Workaround:
  `content/notes/part-5-learning-paradigms/unsupervised-learning/dimensionality-reduction/robust-principal-component-analysis/pursuit.stage.ts`
  and `.../dimensionality-reduction/_shared/low-rank.ts` keep a residual-balanced ADMM.

**ECOD scores its training rows as new rows** (`statistical-methods-1`, "ECOD and COPOD")

- Input: `ecod().fit({ x }).scoreSamples(x)` on the note's worked example (training point (1, 1)).
- Expected: an in-sample score (#{X ≤ z}/n, as pyod's `decision_scores_`): 2 log 8 = 4.159 at (1, 1).
- Got: 3.008. The engine uses (#{X ≤ z} + 1)/(n + 1) with the row already counted, so each training row counts twice.
  New rows score correctly (worked example A 4.394, B 1.622; grid within 9e-16). In the figure (seed 3, 300 points plus
  A and B) point B ranks 128th instead of 126th, and 69 of 302 ranks move (probe `d3-ecod.ts`). Wanted:
  `scoreSamples(x, { inSample: true })` or a `trainScores` param.
- Workaround:
  `content/notes/part-5-learning-paradigms/anomaly-detection/statistical-methods/_shared/statistical-outliers.ts`
  (`tailProbabilityScorer`, used by `MarginalVersusJoint.tsx`).

**coralTransform's apply refuses one row** (`domain-adaptation-1`, "Closed-form CORAL transform")

- Input: `coralTransform(source, target, { eps: 0 })` with scatter matrices 2 diag(4, 1) and 2 [[2, 1], [1, 2]], then
  `apply([[2, 1]])`.
- Expected: (1.732, 1.732), with A = [[0.683, 0.183], [0.366, 1.366]] (the feature-alignment-methods worked example).
- Got: throws "needs at least 2 samples", though mapping a row needs no statistics. Applying to two or more rows gives
  the expected values (probe `d3-coral.ts`).
- Workaround: none needed today (no figure maps a single row).

**The EM solver of the count models refuses an intercept-only count part** (`generalised-linear-models-2`, "An EM solver
for the count models")

- Input: `zeroInflated({ solver: { kind: 'em' } })` on the ten counts of the zero-inflated-and-hurdle-models worked
  example, no features.
- Expected: EM iterates (π, μ) from (0.5, 1): (0.366, 2.049), (0.409, 2.198), (0.431, 2.284), …, converging to the
  Newton fit π̂ = 0.447, μ̂ = 2.353, log-likelihood −15.04.
- Got: throws "needs at least one feature in the count part". With a dummy all-zero feature it converges to the same fit
  in 18 steps. The EM start is the engine's moment start; a `start` option would let the worked iterates be reproduced
  (probe `d3-zip-em.ts`).
- Workaround: none (the note's iterates are worked by hand).

**svgp natural-gradient step diverges on a Student-t likelihood** (`gaussian-processes-1`)

- Input: `svgp` with `likelihood: { kind: 'studentT', df: 30, scale: 0.15 }`, `natural: true`, `naturalRate: 0.5`, on 33
  points.
- Expected: convergence, as with rate 0.2 for 100 steps at every ν.
- Got: divergence, RMSE 12.8 against the truth. Wanted: an adaptive or damped natural step.
- Workaround:
  `content/notes/part-5-learning-paradigms/supervised-learning/gaussian-processes/non-gaussian-likelihood-gaussian-processes/likelihoods.stage.ts`
  uses rate 0.2.

## 2. Behaviour the site needs as an option

### Engine

**quantileForest weights by leaf membership** (`robust-and-quantile-regression-1`, quantile regression forests)

- Sketch: `quantileForest({ weights: 'leaf' | 'bootstrap' })` (also on `forestWeights`).
- Expected: with `'leaf'` (Meinshausen 2006, all rows in the leaf, as the note states) coverage 0.883 and width 1.2072
  at the figure defaults; the bootstrap-count weights give coverage 0.8665 (probes `d2-qrf.ts`, `d2-qrf2.ts`).
- Site: `.../robust-and-quantile-regression/_shared/quantile-studies.ts` calls `forestWeights` with `bags: []`.

**leastTrimmedSquares reweighting with the MAD scale** (`robust-and-quantile-regression-1`)

- Sketch: `leastTrimmedSquares({ reweight: { cutoff, scale: 'mad' | 'consistency' } })`.
- Expected: the note's worked example reweights with the MAD of the LTS residuals; the engine's consistency-corrected
  scale moves the reweighted slope by up to 0.04 (probe `d2-lts2.ts`).
- Site: `reweightedLine` in `.../robust-and-quantile-regression/_shared/robust.ts`.

**sgdRegressor averaging and plain subgradient L1** (`linear-1`, "Penalised SGD regressor")

- Sketch: `sgdRegressor({ average: boolean, l1: 'cumulative' | 'subgradient' })`.
- Expected: `sgdAlgorithm` already equals the site's `sgdRun` to 7e-14 over 60 epochs on the five runs it covers (probe
  `d2-sgd.ts`); the other two runs need averaging (scikit-learn `average=True`, the running mean of every example's
  iterate) and a subgradient L1 step without truncation.
- Site: `sgdRun` in `.../regression/linear/_shared/diabetes.ts`.

**gradientBoostingSurvival with least-squares leaves** (`survival-and-time-to-event-learning-1`, "Cox and AFT losses for
boosting")

- Sketch: `gradientBoostingSurvival({ loss: 'cox', leaves: 'mean' })`, the residuals' mean per leaf (scikit-survival's
  `GradientBoostingSurvivalAnalysis`); today every option, `'friedman'` included, takes a Newton step.
- Expected: at the figure defaults (n 400, 150 rounds, ν 0.1, depth 2, minimum leaf 10, seed 1) test C 0.743 and the
  best test round near 75, as the note says; the Newton leaves give round 55 (probe `d2-boosted-cox.ts`).
- Site: `.../survival-and-time-to-event-learning/_shared/boosted-cox.ts`.

**gpConjugateGradient iteration count per column** (`gaussian-processes-1`, iterative GP inference)

- Sketch: `iterations: number[]` (y first, then each probe) beside today's single maximum.
- Expected: y-solve counts 53, 60, 71, 79 at n = 125, 250, 500, 1000 (the caption and prose quote 53 and 79); the block
  maximum is 56, 64, 74, 87 (probe `d2-gp-cg.ts`).
- Site: `.../gaussian-processes/scalable-and-deep-gaussian-processes/scaling.stage.ts` stays on `cg` +
  `stochasticLogdet`.

**Staged predictions that include stage 0** (`trees-and-ensembles-1`)

- Sketch: `stagedDecisionFunction(x, { includeInit: true })`.
- Expected: first row the initial constant, last row equal to `predict` (already exact).
- Site: `stagedRaw` in `.../trees-and-ensembles/_shared/staged.ts` prepends it.

**Export the Newton gain and leaf value** (`trees-and-ensembles-1`)

- Sketch: `newtonGain(sums, { lambda, gamma })` and `newtonLeaf(G, H, lambda) = −G/(H + λ)`.
- Expected: equal to `newtonSplitScan`'s gain at each scanned threshold (≤ 7e-14, probe `d2-newton.ts`); the figure
  needs the gain at a dragged threshold off the scan.
- Site: `newtonLeaf` in `.../trees-and-ensembles/_shared/second-order.ts`.

**Per-round progress from ngboost** (`trees-and-ensembles-2`)

- Sketch: an `onRound` callback or a session form of `ngboost`.
- Expected: the same fit (equal to 1e-15 today); the worker's progress bar moves per round instead of jumping.
- Site: `.../trees-and-ensembles/_shared/ngboost.ts`.

**Query a randomSurvivalForest from plain trees** (`survival-and-time-to-event-learning-1`)

- Sketch: export the leaf walk, or `survivalForestFromState(state)` reviving a fitted forest from its plain data.
- Expected: the same survival curves as `fitted.survival` for a dragged subject on the main thread.
- Site: `forestHazard` (a four-line leaf walk) in `.../survival-and-time-to-event-learning/_shared/forest.ts`.

**makeSmoothingSpline weights at a point** (`nonlinear-regression-1`)

- Sketch: `makeSmoothingSpline(x, y, { lam }).influence(at): number[]` (the equivalent-kernel weights of every y at
  `at`).
- Expected: equal to `smootherWeights` of the spline at `at`, without n refits per drag.
- Site: `LambdaSweep.tsx` keeps cached unit-response splines.

**hartCondensing without revisit steps** (`nearest-neighbours-1`)

- Sketch: `hartCondensingAlgorithm(..., { recordRevisits: false })`.
- Expected: one step per row examined outside the store; the site's walk is identical in 40 of 40 configurations once
  revisits are dropped (probe `d2-hart.ts`).
- Site: `hartWalk` in `.../nearest-neighbours/_shared/neighbours.ts`.

**adaptiveLassoPath at the exact knots** (`linear-1`)

- Sketch: `adaptiveLassoPath(data, { grid: 'knots' })`, the LARS knots of `larsPath` with `penaltyFactor`.
- Expected: knot coefficients equal to `larsPath({ method: 'lasso', penaltyFactor: adaptiveWeights().weights })`
  (3e-13); the 100-point grid misses a brief exact-support interval in 1 of 750 draws (probe `d2-adaptive-lasso.ts`).
- Site: `.../regression/linear/_shared/adaptiveLasso.ts` calls `larsPath`.

**Histogram cross-validation at a given origin, with its score** (`density-estimation-1`)

- Sketch: `histogramCvScore(x, { width, origin })`, or `bins: { kind: 'cv', origin, widths }` returning the score curve.
- Expected: at origin 0 the least-squares CV criterion picks h = 0.40 on the note's data (HistogramExplorer). Today
  `'cv'` picks a bin count over [min, max] with the first edge at the minimum and returns no score.
- Site: `.../density-estimation/_shared/histograms.ts`.

**ojaPcaAlgorithm in its classic form** (`dimensionality-reduction-1`, streaming PCA)

- Sketch: `ojaPcaAlgorithm({ start, normalise: false, batchSize: 1, learningRate })`.
- Expected: per-row steps w ← w + η y (x − y w) from the given start, which diverge for too large an η (the figure's
  ladder is 0.0003 to 0.01). The engine's step divides by the running variance and averages a batch, so it never
  diverges.
- Site: `.../dimensionality-reduction/_shared/pca-studies.ts`.

**robustPcaAlgorithm 'admm' with residual balancing** (`dimensionality-reduction-1`)

- Sketch: `robustPcaAlgorithm({ solver: 'admm', adaptiveRho: true })`, as `admm` already offers.
- Expected: on the 288 × 40 clip at λ = 0.5/√288 the site's residual-balanced ADMM converges in 43 iterations (0.25 s);
  the fixed-μ engine ADMM runs 1,000 steps (3.6 s) without converging.
- Site: `.../robust-principal-component-analysis/pursuit.stage.ts`.

**Cosine prototype distance at the zero vector** (`multi-task-and-meta-learning-1`, prototypes)

- Sketch: define the cosine distance to or from the zero vector as 1 (scikit-learn's `pairwise_distances`), or an option
  for it.
- Expected: a uniform row of class probabilities at the origin; the engine returns NaN.
- Site: `.../multi-task-and-meta-learning/_shared/prototypes.ts` maps NaN rows to uniform.

**A clusterer that labels many k at once** (`clustering-5`, clustering tendency)

- Sketch: `gapStatistic(x, ks, key, { cluster: hierarchy })` accepting a fitted hierarchy (`labelsAt(k)`), so the
  reference sets are clustered once per set, not once per k.
- Expected: the same gap values; the site caches trees by row values to get there.
- Site: `treeClusterer` in `.../clustering/clustering-tendency-and-cluster-stability/validity.ts`.

**ensembleRuleList at several minimum coverages** (`explanation-by-rules-1`, inTrees)

- Sketch: `minCoverage: number[]`, or export `summarise`, so one harvest serves every threshold.
- Expected: the rule lists at all 13 thresholds are identical to today's; 13 calls take 0.22 s against 0.07 s for one
  harvest (probe `d1-intrees.ts`).
- Site: `.../explanation-by-rules/rule-extraction-from-tree-ensembles/harvest.stage.ts`.

**Fitted Q-iteration conveniences** (`value-based-methods-1`)

- Sketch: the `fit` callback receives the iteration; `fittedQIteration().policy` predicts a batch of states;
  `predictorOf` (in the gaps sketch) exported.
- Expected: greedy returns and start values unchanged (identical today, probe `d1-fqi.ts`).
- Site: `.../value-based-methods/_shared/fitted-q.stage.ts` keys trees by a counter and keeps a two-row greedy.

**Rounding and confidence in the masked-diffusion sampler** (`diffusion-models-1`)

- Sketch: `maskSchedule(schedule, L, K, { rounding: 'nearest' | 'ceil' })` and the same on `unmaskSampler`, plus
  `confidence?: (state, position) => number`.
- Expected: cosine schedule, L = 12, K = 6, nearest rounding reveals 1 1 2 2 3 3; the engine's ceiling reveals
  1 1 1 3 2 4. Counts also differ for cosine K = 2, 3, 4, 8, 16 and linear K = 16 (probe `d3-masked-counts.ts`).
- Site: `revealCounts`, `unmaskTrace` in `.../diffusion-models/_shared/masked-diffusion.ts`.

**Fresh draws in the few-step trainers** (`flow-matching-and-fast-sampling-1`)

- Sketch: `consistencyTrainer` and `progressiveDistillation` accept `sample: (key, n) => x` instead of a finite dataset.
- Expected (the site's former fresh-draw runs at the defaults): consistency one-step W1 0.103, two-step 0.091;
  progressive students (8/4/2/1 steps) 0.120/0.151/0.172/0.186. On 20,000 fixed draws they are 0.100, 0.088 and
  0.111/0.138/0.157/0.172 (probe `d3-few-step-train.ts`).
- Site: `.../flow-matching-and-fast-sampling/_shared/few-step.stage.ts`.

**pcaDetector axis signs as in pca** (`evaluation-1`, PCA monitoring)

- Sketch: sign each axis so its largest loading is positive, as `pca` does.
- Expected: first axis (0.70, 0.72) on the monitoring plane data; `pcaDetector` gives (−0.70, −0.72) (probe
  `d3-pca-monitor.ts`).
- Site: `.../anomaly-detection/reconstruction-methods/_shared/pca-monitoring.ts` flips the axes.

**compareGradientMethods reports a failed method** (`differential-equations-1`)

- Sketch: `GradientEstimate` gains `failed?: string`, with NaN gradients and the counts so far; the comparison goes on.
- Expected: Van der Pol, μ = 2.5, T = 6, rtol 1e-6, loss x(T), x(0) = (2, 0): the backsolve adjoint is marked failed
  ("dop853: required step size is less than spacing between numbers") and the other four methods return gradients.
- Site: `.../neural-ordinary-differential-equations/adjoint.stage.ts` runs each method alone after a throw.

**geodesic sampled at even Euclidean arc length** (`embeddings-of-structured-data-2`)

- Sketch: `geodesic(u, v, steps, { spacing: 'hyperbolic' | 'euclidean' })`.
- Expected: points on the same circle arc, evenly spaced on the page. With even hyperbolic spacing a 24-point polyline
  near the rim cuts the corner (gap 1e-3, 5 steps: (0.963, 0.0007) next to (0.293, 0.293); probe `c-hyperbolic.ts`).
- Site: `geodesicArc` in `.../embeddings-of-structured-data/_shared/hyperbolic.ts`.

### omai-render

**fitRange that includes zero** (catalogue Appendix A, fitRange)

- Sketch: `fitRange(values, fallback, pad, { includeZero: true })`.
- Expected: `resolveLimits({ kind: 'auto', includeZero: true, nice: true, pad: 0.04 }, extentOf(values))`.
- Site: `zeroRange` one-liners in the `_shared/figure-helpers.ts` of part-7 time-series, part-7 online-experimentation
  and part-8, in part-4 `probabilistic-inference/_shared/figure.ts`, and in `ZeroInflatedLearnerExplorer.tsx`.

**fitRange without nice rounding** (Appendix A, fitRange)

- Sketch: `fitRange(values, fallback, pad, { nice: false })`.
- Expected: the padded extent itself (5 % pad, ±1 about a constant value).
- Site: `fitRange` in `lab/src/specimens/.../dimensionality-reduction/_factorisation/figures.tsx`.

**TrainControls: actions slot, highlight and Retrain** (Appendix A, Train button)

- Sketch: `actions?: ReactNode` between the button and the bar; `stale?: boolean` drawing the primary style while
  untrained or stale; the label switching Train → Retrain after a run.
- Expected: the behaviour of the three kept copies.
- Site: `lab/src/views/TrainControls.tsx` (and `useTrainedRun`), the part-6 lab `_shared/worker-run.tsx` `TrainBar`, and
  `_text/tokenisers.tsx` `TrainBar`.

**useSettled for arrays that grow** (Appendix A, useSettled)

- Sketch: `useSettled(values, ms, { immediateWhen: (prev, next) => next.length !== prev.length })`.
- Expected: adding a point updates at once; a drag settles after `ms`.
- Site: `useSettled` in the lab's `_theory/capacity.tsx`.

**Readout groups with a note** (Appendix A, grouped readouts)

- Sketch: a `note?: ReactNode` per group and a grid layout option for `Readouts`.
- Expected: the lab's classifier dashboard (four columns of titled groups, each with a note), outside a `FigureFrame`.
- Site: `ReadoutGroups` in the lab's `_metrics/classifier-dashboard.tsx`.

## 3. Speed

Times are node on the figures' inputs. "0.1.15" marks a re-timing in this stage (probe `e-speed.ts`); the others are
from 0.1.13 and 0.1.14, which the reply says were not worked on. The target is the hand-written or aifn time.

- **P-1 `dynamics` maps.** Lyapunov exponent of the logistic map, 5,000 iterates: 46 ms on 0.1.15 (67 ms before); target
  0.14 ms. Hénon orbit of 30,000 points: 101 ms on 0.1.15 (164 ms); target 57 ms. Bifurcation diagram: 222 ms; target 14
  ms. Figures: `bifurcations-and-chaos/PlaneMaps.tsx`, `BifurcationDiagram.tsx`. Sketch: plain-number maps (`ScalarMap`,
  `VectorMap` with analytic Jacobians) in the gaps file.
- **P-2 `cubicSpline` in EMD; `vmdAlgorithm`.** One 1,024-point spline envelope (60 knots): 0.34 ms on 0.1.15, against
  0.15 ms for the site's hand-written spline, so the 100× gap of the report has closed to about 2×. `vmdAlgorithm` via
  `iterate`, K = 5, 150 iterations: 134 ms; target 15 ms (not re-timed). Site: `time-frequency/_shared/emd.ts` still
  hand-writes its spline; `VmdExplorer.tsx`.
- **P-3 `linprog` per small program** (partly done). 20 × 30 program 3.1 → 1.0 ms in 0.1.15; the ask was 4× to 10×.
  `rademacherAlgorithm` copies its suprema list every step: 0.75 s for 20,000 draws; target 0.08 s. Figures:
  `ProjectionCount.tsx`, `MassartBound.tsx`, `RademacherEstimate.tsx`.
- **P-4 `conv1d` and its gradient.** 300 Adam steps: 1.2 s; target 0.4 s. Figure: `EcgFilterBank.tsx` (8 s at 2,000
  steps).
- **P-5 `nBodyHamiltonian` force, 3 bodies.** 6× to 10× slower per step than a closed form. Site:
  `part-9-curiosities/_shared/gravity.ts`, `lagrange-points/restricted.ts`.
- **P-6 AdaBoost staged decisions by `revive`.** 40 checkpoints of 1,000 depth-2 trees: 4.4 s; target 1.25 s (300
  stumps: 1 s; target 0.3 s). ST-8 is now covered (`stagedDecisionFunction`, §6), so this closes once the site switches
  and re-times. Figures: `BoostingMargins.tsx`, `WeakToStrong.tsx`.
- **P-7 scalar distribution calls.** 400 calls `item(beta(2, 5).prob(x))`: 5.0 ms on 0.1.15 (20 ms before), against 0.26
  ms for one vector call; scalar `logP` 1 µs per call (target 0.05 µs); one `grad` 90 µs. Site:
  `bayesian-statistics/_shared/beta.ts`, `density-ratio-estimation/_shared/ratio.ts`, `logistic-regression/logistic.ts`.
- **P-8 paths and dense kernels.** Four elastic-net paths (diabetes): 0.5 s; target 15 ms. Group lasso, 71 fits: 66 ms;
  target 7 ms. NMF, 150 sweeps: 0.3 s; target 0.12 s. Sparse random projection 150 × 3,000: 3.8 s; target 2.5 s.
  InfoNCE/NWJ on 512 × 512: 0.7 s per drag; target 0.26 s. Full table in the gaps file §2.
- **P-9 `emAlgorithm` on a scalar linear-Gaussian model.** 200 points: 140 ms per iteration.
- **P-10 ODE steppers on plain arrays.** PID or pendulum simulation: 25 ms; target 3 ms.
- **P-11 `optim` gradient descent.** 27 µs per step; target 3 µs.
- **P-12 HiPPO LegS at N = 64.** 84 ms per change, 2× to 4× aifn.
- **P-13 full-batch MLP step on the grokking task.** 30 ms per step (1,200 steps about 40 s).
- **Decision transformer training** (`model-based-and-offline-1`). About 15 ms per gradient step even at context 4,
  width 16, one layer (300 steps 4.5 s); target about 1 s for a small model. Figure:
  `decision-transformer/TargetReturn.tsx` uses RvS instead.
- **Off-policy actor-critics** (`policy-methods-2`). `ddpg`, `td3`, `sac` with 2 × 32 hidden units on Pendulum-v1: 570,
  500 and 315 steps per second (6,000 steps 10.6, 12.1, 19.2 s); target training on load. Figure:
  `continuous-control-on-a-pendulum/ContinuousControl.tsx`.
- **Exact t-SNE** (`unsupervised-learning-1`). 240 points in 3-D, perplexity 30, 500 iterations: 1.32 s on 0.1.15 (1.6 s
  before); target 0.5 s (a Float64Array gradient when nothing is traced).
- **runBandit** (`online-convex-optimisation-1`). The one-point bandit sweep takes about 1.3 s, 3× the site's former
  loop (probe `d1-bandit-stage.ts`). Figure: `bandit-convex-optimisation/OnePointBandit.tsx`.
- **twoLevelAgent** (`hierarchical-and-goal-conditioned-1`). 2× slower than the site's former loop at k = 10 and 5× at
  k = 1; it copies a low-level row per step (probe `d1-two-level.ts`). Figure: `TwoLevelMaze`.
- **Sequential off-policy estimators** (`model-based-and-offline-2`). `perDecisionIs`, `weightedPerDecisionIs`,
  `sequentialDoublyRobust`: about 2.5× the former loop, 2 s at 200 repeats (probe `d1-ope-seq.ts`). Figure:
  `OpeHorizon`.

## 4. Missing methods still hand-written on the site

The first two were listed as available in the reply but are not in 0.1.15. The rest are the reply's "Partly" and "Open"
tables (§4), with what is still missing. Site paths are the stand-ins.

**Stability region of a linear multistep method** (`differential-equations-1`; also DY-5)

- Missing: the amplification polynomial ρ(ζ) − z σ(ζ) on a grid (or its boundary locus) for any multistep method, and
  BDF / Adams coefficient tables. Only the Runge-Kutta `stabilityRegion` and `boundaryLocus` exist.
- Expected (from the definition): Adams-Bashforth 2 is stable on the real interval (−1, 0), AB3 on (−6/11, 0); BDF1 and
  BDF2 are A-stable.
- Site: `.../differential-equations/_shared/multistep-stability.ts`.

**Rank measures from one co-ranking matrix, at many K** (`manifold-learning-2`)

- Missing: `coRankingQuality(q, k)` or `coRankingCurves(q)` returning trustworthiness, continuity and R_NX at every K
  from one co-ranking matrix.
- Expected: equal to `trustworthiness`, `continuity` and `rnxCurve` to 1.1e-16 over K = 1..80 at n = 300, in about 18
  ms; calling those per K takes 6.4 s (probe `d1-coranking.ts`).
- Site: `rankQuality` in `.../manifold-learning/_shared/embeddings.ts`.

**χ² limit of T² and Box's limit of Q** (`evaluation-1`, PCA monitoring)

- Missing: beside `hotellingLimit` and `jacksonMudholkarLimit`, the large-sample χ²_k limit of T² and Box's g χ²_h limit
  of Q (g = θ₂/θ₁, h = θ₁²/θ₂ over the residual eigenvalues).
- Expected (from the definition): χ²_k quantile at the level; Box g χ²_h quantile.
- Site: `.../anomaly-detection/reconstruction-methods/_shared/pca-monitoring.ts`.

**Resized crop and colour jitter that move annotations** (`image-augmentation-1`; partly)

- Missing: `withRandomResizedCrop` maps and clips boxes and resamples masks by nearest neighbour, as `withRandomCrop`
  does; today boxes and masks are dropped on resize.
- Expected: none recorded (the rule is torchvision's ten-attempt crop).
- Site: `resizedCrop`, `colourJitter` in `.../image-augmentation/_shared/augment.ts`.

**Edit operations of a word alignment** (`engine-sweep-2`; partly)

- Missing: `editOperations(reference, hypothesis)` → `{ op: 'hit' | 'sub' | 'del' | 'ins', ref?, hyp? }[]`, the
  alignment `editCounts` counts.
- Expected: the operations tally to `editCounts` exactly (rapidfuzz tie-breaking, shared prefix and suffix as hits).
- Site: `editOps` in `part-4.../text-metrics/_shared/text.ts` and `part-7.../text-representation/_shared/text.ts`.

**Per-order detail in the text-metric breakdowns** (`engine-sweep-2`; partly)

- Missing: chrF per-order `charPrecision1..N`, `charRecall1..N`; BLEU `matched1..4`, `total1..4`; ROUGE `matches`,
  `lcs`.
- Expected: `precision_n = matched_n / total_n` equal to today's `precision1..4`.
- Site: `chrfOrders` and friends in `part-4.../text-metrics/_shared/text.ts`.

**LOESS diagnostics** (`nonlinear-regression-1`; partly)

- Missing: `loess(..., { diagnostics: true })` → `{ fitted, enp, traceL, robustnessWeights, localFit(x0) }` as R's
  `loess` reports (enp, one.delta, two.delta), and `loessSpan(x, y, { criterion: 'aicc' | 'gcv' })`.
- Expected: traceL equal to the trace of the hat matrix from `smootherWeights`; no R values are recorded.
- Site: `.../nonlinear-regression/_shared/loess.ts`.

**Non-negative final estimator for stacking** (`trees-and-ensembles-3`; partly)

- Missing: `positive: true` on `linearModel` (or `finalEstimator: 'nnls' | 'convex'` in `stackingRegressor`), a
  `blend: { holdout }` mode, and the out-of-fold matrix Z in the params.
- Expected: the `nnls` weights on the out-of-fold predictions (scikit-learn `LinearRegression(positive=True)`).
- Site: `.../trees-and-ensembles/_shared/stacking.ts`.

**Rotation matrix from rotateLoadings** (`dimensionality-reduction-2`; partly)

- Missing: `rotateLoadings(..., { returnDetails: true })` → `{ loadings, rotation, criterion, iterations }`, and Kaiser
  `normalise`.
- Expected: on mtcars the varimax rotation is 46.456° and the criterion rises 0.102 → 0.166 (VarimaxRotation caption;
  probe `rotate-study.ts`).
- Site: the `lstsq` angle recovery in `.../dimensionality-reduction/_shared/factor-rotation.ts`.

**Given parameters and partial dependence in labellingFunctions** (`programmatic-weak-supervision-1`; partly)

- Missing: per-function `accuracies` and `coverages` arrays; `copies: { from, to, probability }[]`; realised accuracies
  and dependent pairs in the truth.
- Expected: none recorded (seeded draws).
- Site: `simulateVotes`, `promptLabellers` in `.../programmatic-weak-supervision/_shared/lf-simulation.ts`.

**gMLP spatial gating unit** (`foundations-1`; partly)

- Missing: `SpatialGatingUnit({ patches, channels, causal?, key })`, Z₁ ⊙ (W LN(Z₂) + b) with W ≈ 0 and b = 1 at init.
- Expected (from the definition): at initialisation the unit returns Z₁.
- Site: `spatialGatingUnit` in `.../feedforward-networks/foundations/_shared/mlp-mixer.ts`.

**More knowledge-graph models and losses** (`embeddings-of-structured-data-1`; partly)

- Missing: TransH, TransR, CP, SimplE, TuckER; 1-N cross-entropy; self-adversarial negatives; Bernoulli corruption;
  fresh corruptions per step; N3.
- Expected: none recorded. No figure needs them yet.

**Random affine and rotation modifiers** (`image-augmentation-1`)

- Sketch: `withRandomAffine(input, { degrees, translate, scale, shear, fill, key })`,
  `withRandomRotation(input, { degrees, fill, key })`, boxes replaced by the upright box of their mapped corners,
  matrices in `truth.latents`; a batched rotate (`image.rotate` takes about 60 µs per 16 × 16 image, 1 s of a 2 s
  figure).
- Expected: none recorded.
- Site: `warp`, `rotation` in `.../image-augmentation/_shared/augment.ts`; `rotateRows` in `rotation-study.ts`.

**RandAugment and TrivialAugment** (`image-augmentation-1`)

- Sketch: `withRandAugment(input, { n, magnitude, scale, key })`, `withTrivialAugment(input, { key })`, the 14
  operations at AutoAugment's ranges.
- Expected: none recorded.
- Site: `randAugment` in `.../image-augmentation/_shared/augment.ts`.

**Augmentation modifiers for tabular and point data** (`augmentation-principles-1`)

- Sketch: `withJitter(input, { sd, columns, key })`, `withRandomRotation(input, { maxAngle, plane, centre, key })`,
  `withRandomScaling(input, { range, centre, key })`, draws in `truth.latents`.
- Expected: none recorded.
- Site: `.../augmentation-principles/_shared/augmentation-families.stage.ts`.

**Self-paced learning** (`curricula-and-mixtures-1`)

- Sketch:
  `selfPaced(estimator, data, { loss, lambda0, startFraction, growth, rounds, weighting: 'hard' | 'linear' | 'log' })` →
  `{ fitted, rounds }`.
- Expected: none recorded.
- Site: `selfPacedRounds` in `.../curricula-and-mixtures/_shared/self-paced.ts`.

**Mixture sampling weights** (`curricula-and-mixtures-1`)

- Sketch: `temperatureWeights(sizes, T)`, `unimaxWeights(sizes, budget, maxEpochs)`,
  `epochsPerSource(weights, sizes, budget)`.
- Expected (from the definition): `temperatureWeights([100, 10, 1], 2)` = [0.7061, 0.2233, 0.0706];
  `unimaxWeights([100, 10, 1], 60, 2)` = [0.6333, 0.3333, 0.0333] (the smallest takes 2, the next 20, the largest 38).
- Site: `.../curricula-and-mixtures/_shared/mixtures.ts`.

**Density-model outlier detector** (`density-and-distance-methods-1`)

- Sketch: `densityDetector({ model: 'kde' | 'gaussianMixture', contamination, leaveOneOut })` and
  `GaussianKde.logpdfLeaveOneOut()`.
- Expected (from the definition): leave-one-out density (n f̂(xᵢ) − K(0)) / (n − 1) at each training row.
- Site: `fitDensityScore` in `.../density-and-distance-methods/_shared/densityModel.ts`.

**ADBench synthetic anomaly types** (`evaluation-1`)

- Sketch:
  `anomalyTypes(normal, { type: 'local' | 'global' | 'dependency' | 'clustered', n, contamination, alpha, key })` with
  `truth.logRatio`.
- Expected: none recorded (alpha defaults 5, 1.1, 5).
- Site: `anomalySet` in `.../anomaly-detection/evaluation/_shared/anomaly-types.ts`.

**Optimistic multiplicative weights** (`prediction-with-expert-advice-1`)

- Sketch: `optimistic: true` on `multiplicativeWeightsAlgorithm`, playing softmax(η (U_t + u_t)).
- Expected (from the literature): in a zero-sum game with an interior equilibrium (rock-paper-scissors) the last iterate
  converges to it; plain MWU spirals outwards.
- Site: `optimisticHedgeAlgorithm` in `.../prediction-with-expert-advice/_shared/games.ts`.

**Frozen and pretrained towers in the dual-encoder trainer** (`multimodal-representations-1`)

- Sketch: initial parameters per tower, `freeze?: 'a' | 'b'`, fixed or learned temperature, `onCheckpoint`.
- Expected: none recorded.
- Site: `.../multimodal-representations/_shared/two-tower.ts`.

**Nonlinear ICA by contrastive learning** (`theory-of-representation-learning-1`)

- Sketch: `timeContrastiveLearning`, `generalisedContrastiveLearning`, `permutationContrastiveLearning`, and a
  `nonstationaryMixture` dataset.
- Expected: none recorded.
- Site: `.../theory-of-representation-learning/_shared/nonlinear-ica.ts`.

**Fourier and wavelet regression bases** (`nonlinear-regression-1`)

- Sketch: `fourierBasis(x, { period, harmonics, intercept })`, `waveletBasis(x, { wavelet, level, range })` as
  `SmoothBasis`.
- Expected (from the definition): columns 1, sin 2πkx/P, cos 2πkx/P; penalty diag((2πk/P)⁴); Haar columns equal to
  `waverec` of unit coefficient vectors.
- Site: `design` in `.../nonlinear-regression/_shared/bases.ts`.

**Silverman's equivalent kernel** (`nonlinear-regression-1`)

- Sketch: `splineEquivalentKernel(lambda, n, density?)` → `{ bandwidth, kernel(u) }`.
- Expected (from the definition): K(u) = ½ e^(−|u|/√2) sin(|u|/√2 + π/4), so K(0) = 0.35355; h = (λ/(n p))^(1/4).
- Site: `silvermanKernel`, `splineBandwidth` in `.../nonlinear-regression/_shared/linear-smoothers.ts`.

**Deep GP prior and DSVI** (`gaussian-processes-1`)

- Sketch: `deepGpPrior({ layers, inputSkip }).sample(x, key)` returning every layer, and a `deepGp` estimator.
- Expected: none recorded.
- Site: `deepGpDraw`, `twoLayerCovariance` in `.../gaussian-processes/_shared/deep.ts`.

**Mixture discriminant analysis** (`generative-classifiers-1`)

- Sketch: `mixtureDiscriminant({ subclasses, covariance, maxIter, tol, nInit })` with `predictProba`, `subclassProba`.
- Expected: with one subclass per class it reproduces `discriminantAnalysis`'s LDA errors exactly (the stand-in does).
- Site: `.../generative-classifiers/_shared/mda.ts`.

**Monotone and interaction constraints in boosting** (`trees-and-ensembles-3`)

- Sketch: `monotoneConstraints`, `interactionConstraints` on the gradient and histogram boosters; export
  `boostingEstimator` and `GrowerFactory`.
- Expected: unconstrained, the stand-in matches the engine booster to 1e-17; constrained predictions are monotone in the
  feature.
- Site: `.../trees-and-ensembles/_shared/monotone.ts`.

**Bayesian additive regression trees** (`trees-and-ensembles-3`)

- Sketch: `bart({ trees, k, nu, q, alpha, beta, burn, draws })` with `predictDraws`, `sigmaTrace`, `variableCounts`; a
  `normal-known-variance` leaf model.
- Expected: none recorded.
- Site: `.../trees-and-ensembles/_shared/bart.ts` (one feature only).

**Two-class boundary of discriminant analysis** (`classification-1`)

- Sketch: a `boundary: { coef, intercept }` field (or binary `coef` of shape [1][d]).
- Expected: `coef[1] − coef[0]` and its intercept, scikit-learn's single log-odds row.
- Site: `.../classification/_shared/linear-classifiers.ts` reads it off `decisionFunction` at three points.

**Penalty centre in linearModel (L2-SP)** (`transfer-and-meta-learning-1`)

- Sketch: `linearModel({ alpha, centre: { coef, intercept }, penaliseIntercept })` penalising α/2 ‖β − centre‖².
- Expected (from the definition): equal to the zero-centred fit of y with offset x · centre, plus centre; as α grows the
  coefficients tend to the centre.
- Site: `fitTowards` in `.../transfer-and-meta-learning/_shared/transfer-curves.ts`.

**Multivariate likelihood cross-validation in gaussianKde** (`density-estimation-2`)

- Sketch: `bandwidth: 'cv-likelihood' | 'cv-least-squares'` for [N, D] data, and `bandwidthCriterion(x, factor)`.
- Expected (from the definition): the factor maximising Σᵢ log((n f̂(xᵢ) − K(0))/(n − 1)); the stand-in searches a
  20-point log grid.
- Site: `kdeLikelihoodFactor` in `.../density-estimation/_shared/comparison.ts`.

**Deep embedded clustering** (`clustering-2`)

- Sketch: `deepEmbeddedClustering.with({ nClusters, encoder, pretrain, steps, power, balance, gamma })`,
  `studentTAssignments`, `decTarget`.
- Expected: none recorded.
- Site: `.../clustering/_shared/deep-clustering.ts`.

**Eigenvalues from the spectral embeddings** (`manifold-learning-1`)

- Sketch: `eigenvalues` (and `psi` for `diffusionMap`) in the fitted params.
- Expected (from the definition): the map at time t equals λᵗ ψ; the stand-in fits t = 1 and 2 and takes the ratio.
- Site: `diffusionSpectrum` in `.../manifold-learning/_shared/diffusion.ts`.

**Geodesic distances on a disconnected graph** (`manifold-learning-1`)

- Sketch: `geodesicDistances(x, k, { disconnected: 'infinity' })` returning Infinity for unreachable pairs and
  `components`.
- Expected: no throw; Infinity between components; `components` equal to the count of connected components.
- Site: `.../manifold-learning/_shared/graphs.ts`.

**Neighbour-truncated kernel in diffusionMap** (`unsupervised-learning-1`)

- Sketch: `diffusionMap({ nNeighbors, epsilon, alpha, time })`, kernel zeroed off the symmetrised k-NN graph.
- Expected: Swiss roll of 240 points, ε the squared mean distance to the 6th neighbour: the first coordinate has
  Spearman correlation 1.00 with position along the roll (dense kernel: 0.29).
- Site: `neighbourDiffusionMap` in `part-5.../unsupervised-learning/_shared/manifold.ts`.

**Regularised CCA with directions** (`dimensionality-reduction-1`)

- Sketch: `reg` on `cca` and `canonicalCorrelations`; `canonicalDirections(x, y, { reg })` → `{ a, b, correlations }`.
- Expected: at κ = 0 the correlations of `canonicalCorrelations`; unit-variance canonical variates.
- Site: `regularisedCca` in `.../dimensionality-reduction/_shared/cca.ts`.

**OPTICS ξ extraction** (`clustering-2`)

- Sketch: `optics({ clusterMethod: 'xi', xi, minClusterSize, predecessorCorrection })` and `opticsXi(ordering, ...)`
  with the steep areas.
- Expected: scikit-learn's `cluster_optics_xi`; the stand-in is checked against its `_extend_region` cases.
- Site: `.../clustering/_shared/optics-xi.ts`.

**Heat-kernel weights on the neighbour graph** (`manifold-learning-1`)

- Sketch: `spectralEmbedding({ affinity: 'heat', heatWidth })`.
- Expected (from the definition): w_ij = exp(−‖xᵢ − xⱼ‖²/t) on the symmetrised k-NN edges, 0 elsewhere.
- Site: `heatEigenmaps` in `.../manifold-learning/_shared/graphs.ts`.

**UMAP's directed memberships** (`manifold-learning-1`)

- Sketch: `directed: { indices, weights }` in `fuzzySimplicialSet`.
- Expected (from the definition): w(j | i) = exp(−(d − ρᵢ)/σᵢ), each row summing to log₂ k by the σ calibration.
- Site: `umapView` in `.../manifold-learning/_shared/neighbourhoods.ts`.

**A histogram as a distribution** (`density-estimation-2`)

- Sketch: `histogramDistribution(x, { bins, range, pseudocount })` with `prob`, `logProb`, `cdf`, `sample`, 1-D and 2-D.
- Expected (from the definition, scipy `rv_histogram`): data [0, 0.5, 1.5], edges [0, 1, 2]: `prob(0.2)` = 2/3,
  `cdf(1)` = 2/3.
- Site: `fitHistogram` in `.../density-estimation/_shared/comparison.ts`.

**A hypernetwork module** (`foundations-1`)

- Sketch: `HyperNetwork(target, conditioning, { hidden, chunks, outputScale })` with `weights` and `applyTarget`.
- Expected: none recorded.
- Site: `.../feedforward-networks/foundations/_shared/hypernetwork.ts`.

**Activation patterns and linear regions** (`foundations-1`)

- Sketch: `activationPatterns(net, x)`, `linearRegions(net, { box, resolution } | { line, exact: true })`.
- Expected: none recorded.
- Site: `.../feedforward-networks/foundations/_shared/linear-regions.ts`.

**Random pruning masks** (`training-2`)

- Sketch: `randomMask(params, sparsity, key, { include })` beside `magnitudeMask`.
- Expected (from the definition): exactly the given fraction removed per layer (or globally).
- Site: `.../feedforward-networks/training/_shared/lottery-run.ts`.

**Score distillation (SDS) and VSD** (`diffusion-models-2`)

- Sketch: `scoreDistillationGradient(model, schedule, render, params, key, { t, weighting, baseline, fakeModel })` and a
  `scoreDistillation` algorithm.
- Expected: at the figure defaults (class "top", w = 0, tanh renderer, SGD 0.5, 32 particles, 300 steps, seed 0, t ~
  U(0.02, 0.98), w(t) = σₜ²) a final rms distance to the class mean near 0.045.
- Site: `sdsTrace`, `sdsField` in `.../diffusion-models/_shared/score-distillation.ts`.

**Random-walk visit counts** (`engine-sweep-2`)

- Sketch: `walkVisitCounts(g, start, { walks, length, restart, key })`, `importanceNeighbourhood(g, u, { T })`.
- Expected (from the definition): with restart the normalised counts estimate personalised PageRank; the T weights sum
  to 1.
- Site: `visitCounts` in `.../pinsage-family/_shared/pin-board-walks.ts`.

**Maximal marginal relevance** (`nlp-tasks-1`; also RP-10)

- Sketch: `maximalMarginalRelevance(relevance, similarity, { k, lambda, candidates })` → `{ order, gains }`.
- Expected (from the definition): relevance `[0.9, 0.8, 0.3]`, similarity `[[1, 0.9, 0.1], [0.9, 1, 0.2], [0.1, 0.2, 1]]`,
  λ = 0.5 and k = 3 give order [0, 2, 1] and gains [0.45, 0.1, −0.05].
- Site: inline in `.../diversified-re-ranking/MmrFigure.tsx`.

**Quantisation with a chosen range; MSE range setting** (`engine-sweep-2`)

- Sketch: `quantParams(x, { bits, symmetric, range, restricted })`, `mseRange(x, { bits, symmetric, grid })`.
- Expected (from the definition): a number c gives the range [−c, c]; `restricted` uses −(2^(b−1) − 1)..2^(b−1) − 1.
- Site: `clippedParams`, `bestClip` in `part-8-practice/engineering/inference/_shared/clipping-study.ts`.

**Heteroscedastic GP regression** (`gaussian-processes-1`)

- Sketch: `svgp` likelihood `{ kind: 'heteroscedasticGaussian' }` with a latent log-variance GP.
- Expected: none recorded. No figure yet.

**Collapsed Gibbs for Dirichlet process mixtures** (`clustering-2`)

- Sketch: `dpMixtureGibbs.with({ alpha, base: normalWishart(...), sweeps, burnIn })` (Neal 2000, algorithm 3).
- Expected: none recorded. No figure yet.

**Perplexity calibration as a traced algorithm** (`manifold-learning-1`)

- Sketch: `perplexityCalibrationAlgorithm(sqdistRow, perplexity)`, one bisection step per step.
- Expected (from the definition): the final β equals `conditionalProbabilities`' β, where the row entropy is log₂ of the
  perplexity. No figure yet.

**discriminantAnalysis: Friedman's weighting and a diagonal target** (`generative-classifiers-1`)

- Sketch: `mixWeighting: 'convex' | 'scatter'`, `shrinkageTarget: 'identity' | 'diagonal'`.
- Expected (from the definition): `'scatter'` gives ((1 − λ)S_k + λS)/((1 − λ)n_k + λn); a diagonal target at γ = 1
  equals Gaussian naive Bayes. No figure yet.

**Leaf refresh for frozen trees** (`value-based-methods-2`; low priority)

- Sketch: `refitLeaves(fitted, data)` for trees and forests.
- Expected (from the definition): same splits; each leaf the mean of the new targets in it. No figure yet.

**Oblique rotations** (`dimensionality-reduction-2`)

- Sketch: `obliqueRotation(loadings, 'promax' | 'oblimin' | 'geomin', { power, gamma })` →
  `{ pattern, structure, factorCorrelation }`.
- Expected: none recorded. No figure yet.

## 5. aifn-migration requests still open after the recheck

The catalogue's §5 was not reviewed for 0.1.15, so this stage checked each of its 89 IDs against the 0.1.15 source by
name and options: 11 are covered (§6), 52 partly and 26 open. A same-named function without the requested option counts
as partly. Each heading names, in brackets, what already exists; "Missing" lists the rest. The expected outputs are the
gaps file's; most of these requests record none beyond "reproduce the aifn generator".

### Datasets

**DS-1 simulators with known truth** (partly)

- Missing: `modularArithmetic` `fraction` and `truth.fourierBasis`; `heatOperator`
  `prior: 'decay' | { kind: 'gaussian', modes, alpha }`; `implicitFeedback` `density` and a per-user held-out split;
  `weibullPhSurvival` (0/1 treatment, `followUp` cap, `round`, given coefficients, `survival(x, times)`);
  `learnerResponses`; `ratingPopulation`; `focalPlayer`; `plantedSubgroups`; `parallelWaves`; `bishopInverse`;
  `lowRankTarget`; `periodicGaussianField`; `coverageProblem` with `solveProbabilities`; `syntheticPreferences`;
  `contextualBandit` (model error and bias, reward model, true value); `logBandit`; `odeFailureCase`; `discInRing`;
  `reflection`. Near misses exist (`survivalData`, `eloGames`, `loggedBandit`, `makeLowRankMatrix`) with other laws or
  knobs.
- Expected: the aifn generators' laws and truths that the captions state.

**DS-3 tuning testbeds** (partly: `forrester` exists)

- Missing: `svmTuningSurface`, `tuningTables`, `learningCurves`, `learningCurveSurface`.
- Expected: aifn's tables and curve families exactly (the 21 × 21 SVM table is data).

**DS-4 images, glyphs and paired shapes** (partly: `digitFont`, `digitGlyphs`, outline fonts exist)

- Missing: `digitGlyphs` `size: 'font'` (native 5 × 7), `flip`, `perClass`; `noisyDigits`; `strokeGlyphs`;
  `shapeTexture`; `renderShapes`; `pairedShapes`; `fontVectors()` (raw values, glyph `advance`, `width`, `display`,
  `handle`, `anchor`); `glyphContoursOf(vector, glyph)`.
- Expected: aifn's renderings pixel for pixel (5 × 7 and 16 × 16 tiles).

**DS-9 time-series generators** (partly: `coalMiningCounts`, `sinusoids({ uneven })`, `changepointSeries` with `'ar'`)

- Missing: `arRegimes` (fixed changepoints, given AR coefficients); `sinusoids` `sampling: 'gaps'`, `gapFraction`,
  `gaps`, `span`; `delayedPair`; `motifSeries` (random walk, 1.5-period sine motif, 30-sample fast-sine discord);
  `syntheticEcg`, `syntheticBeat`; `mitBihRecord208({ decimate })` or `beats` annotations on `electrocardiogram`;
  `changepointSeries` `meanGap`, `minJump`, `minRatio`, `kind: 'ar-regimes'`, `coefficients`.
- Expected: record 208 with its 509 beat annotations (vendored on the site in
  `sparse-representations/_shared/mit-bih-208.ts`); otherwise none recorded.

**DS-10 classification task generators** (partly: `checkerboard` exists)

- Missing: `classifierLogits`, `quantileModelOutputs`, `xor` `kind: 'uniform'`, `twoViewClasses`,
  `lineThresholdProblem`, `feasibilityTask` (two class blobs joined by a corridor along a lower arc).
- Expected: none recorded.

**DS-11 one-dimensional regression curves** (partly: `curve`, `sineCurve`, `stepCurve`, `glmCurve` exist)

- Missing: `stepCurve` variant `'sign'`; `bumpCurve`, `cubicCurve` presets; `sineCurve` `range`; `glmCurve` `range` and
  `mean: 'exp-linear' | 'curve1d-gamma'`; `interactionTask`; `linearRegression({ n, weights, noise })` with given
  weights.
- Expected: none recorded.

**DS-12 data modifiers** (partly: `shuffleRows`, `withPrevalence`, `withLabelNoise` exist)

- Missing: `linearTransform(matrix)`, `inputJitter({ sd, copies })`, `featureDropout({ rate, copies, mask })`.
- Expected: none recorded.

**DS-13 sets, point clouds, molecules and graph families** (partly in name only)

- Missing: `numberSets`; `shapeClouds`; `smallMolecules({ count })` with chain and ring scaffolds and per-atom truth
  (today a fixed SMILES list); `moleculeGraph`; `countFingerprints`; `graphFamilies` restricted to cycles, stars and
  random recursive trees in turn, with size labels.
- Expected: none recorded.

**DS-14 unsupervised structure** (partly in name only)

- Missing: `swissRoll` `height` (fixed at 21); `factorCovarianceData` `loadings: 'blocks'` and
  `uniquenesses: { geometric }`; `cocktailParty` (or `mixedSources` `kind: 'cocktail'`).
- Expected: Swiss roll of height 8; cocktail sources sin 2t, sgn sin 3t and (1.7t mod 2) − 1 on [0, 8), mixing U[0.2,
  1.2].

**DS-15 `seasonalSeries` level, phase and amplitudes** (partly in name only)

- Missing: `level`, `phase: 'random' | number`, `amplitudes: number[]` per harmonic.
- Expected: stores at levels 1000, 120 and 12; weekly harmonics [1, a₂] at phase 0.

**LT-10 expectile GAM (LAWS) and `additiveData`** (open)

- Missing: penalised-spline expectile regression with asymmetric weights (only the linear `expectileRegressor` exists);
  `additiveData` with non-Gaussian families and known components.
- Expected: none recorded.

**TU-10 line decimation** (open)

- Missing: LTTB and min–max bucket decimation (`decimate` and `downsample` are signal resampling).
- Expected (from the definition): LTTB keeps the first and last points and one point per bucket; min–max keeps each
  bucket's extremes.

### Stepped algorithms

**ST-1 inductive logic programming with traces** (partly: `metagolAlgorithm`, `learnFromFailuresAlgorithm`,
`foilAlgorithm`, `progolAlgorithm`, `lgg`, `rlgg` exist)

- Missing: Metagol per-resolution `events`, `stopped`, `inventedPrefix` (invented names are `${target}_1`);
  learnFromFailures constraint toggles, typed predicates, per-step example outcomes, `testedAt`, `prunedAt`, `prunedBy`;
  `foilProblem` and FOIL state (`t`, coverage lists, `start`/`done` events, `removed`, `newlyCovered`);
  `bottomClauseSearch`; `lggTrace`, `lggClausesTrace`, `rlggTrace`, `thetaSubsumptionTrace`; `conjunctionLattice`,
  `topDownSearch`, `bottomUpSearch`; `mineClosedRules` (AMIE), `predictLinks`; `propositionalise`, `featureTable`; the
  `logic/synthesis` module (`stringVersionSpace`, `countByLength`, `topPrograms`, `runStringProgram`).
- Expected: Metagol 29 events at one clause, accepted at event 68; 1,160, 12,616 and 314 events across the
  InventionCompare settings; invented name `inv1`.

**ST-2 rule learners with sub-step events** (partly: `ripperAlgorithm`, `coveringAlgorithm`, `corelsAlgorithm`,
`ruleQuality`, `ruleFit`, `discoverSubgroups` exist)

- Missing: `ripperAlgorithm({ trace: 'phases' })` with structured grow/prune/accept/delete/optimise events;
  `coveringAlgorithm({ trace: 'beam' })`; `corelsAlgorithm({ order, record: 'nodes' })`; `c45RulesAlgorithm`,
  `pessimisticError(n, e, cf)`; `booleanRuleColumnGenerationAlgorithm`; `classAssociationRules`, `cbaAlgorithm`, `cmar`;
  `ruleListPosterior` with counts; `mineAntecedents({ keepEquivalent })`; `ruleQuality('foil-gain')`;
  `fitCovering({ thresholds: 'quantile', bins })`; `ruleFitPath`, `ruleFitImportances`; `intervalSelectors`;
  optimistic-estimate pruning for Klösgen at any `a` (today only WRAcc, a = 1).
- Expected: 26 two-condition Titanic antecedents and 36 at three; omai finds 25 and 33.

**ST-3 Bayesian optimisation with its posterior in every state** (partly: `bayesianOptimisationAlgorithm` records the
posterior, acquisition and batch)

- Missing: `surrogate: { kind: 'random-forest' }` with `treePredictions`; `logCost`; `interleaveRandom`;
  `local-penalisation` batches; `constraints` with constraint mean, sd and feasibility;
  `multiFidelityBayesianOptimisationAlgorithm`.
- Expected: none recorded.

**ST-4 traces of inference and sequence algorithms** (partly: HMC trajectories, clutter EP, decode, beam and speculative
states exist)

- Missing: `nealsFunnel` `standardiseNeck: false` (aifn's (v, z) form); clutter EP state with `cavity`, `tiltedMoments`
  and per-step `logEvidence`; `exactPosterior` with `lower`, `upper`, `points`; `blellochScanAlgorithm`,
  `hillisSteeleScanAlgorithm`; `flashAttentionAlgorithm`; `expectedTokensPerCall`.
- Expected: none recorded.

**ST-5 linear-model steps and paths** (partly: `sgdAlgorithm`, `subsetAlgorithm`, `landweberAlgorithm`, `filterFactors`
exist)

- Missing: subgradient L1 and the penalised objective and `zeros` in the SGD state (see §2); `subsetPath` over every
  size with the `all: { sizes, rss }` cloud; `forwardStagewiseAlgorithm`, `forwardStagewisePath`; `ridgeHypergradient`,
  `ridgeHyperDescentAlgorithm`; `filterFactors(…, 'landweber')` and `omega` in the Landweber state.
- Expected: none recorded.

**ST-6 TPE, BOHB, PBT and fidelity schedules** (partly: `tpeAlgorithm`, `simulateSchedule` exist)

- Missing: `bohbAlgorithm`, `populationBasedTrainingAlgorithm`, `pbtToyProblem`.
- Expected: none recorded.

**ST-7 logic programming steps** (partly: `martelliMontanari`, `sldAlgorithm`, `sldTree`, Datalog exist)

- Missing: `termToString(t, { spacing: 'standard' })` (`f(X, Y)`); SLD resolve/alternative events with unifier, clause,
  choices and goals; `sldTreeNodes` with `created`, `closed`, `pruned`/`limit` status; `leastHerbrandModel` for programs
  with function symbols, `maxRounds` and `fixpoint: false`; `herbrandBase`; parse errors with `{ line, column }`.
- Expected: `nat(0). nat(s(X)) :- nat(X).` stops at the round bound with `fixpoint: false`.

**ST-10 Gittins index** (open; also LT-8)

- Missing: the Gittins index of a Beta-Bernoulli arm with discount γ, by calibration or backward recursion.
- Expected: none recorded (the site's calibration is the reference).
- Site: `bayesian-and-frequentist-bandits/GittinsIndex.tsx` calibrates with `betaincinv`.

**ST-11 and ST-12 site-composed rule and logic sketches** (partly; `linprog` `pivotRule: 'bland'` exists)

- Missing: everything under ST-1, ST-2 and ST-7; a `bottomClause` literal order by background fact (the Progol figure's
  clause numbers moved); `ruleSetDescriptionLength(…, { code: 'jrip' })`; `bayesianRuleListAlgorithm` with given
  `antecedents`, `prior: 'letham'`, `moves: ['move', 'add', 'remove']`;
  `columnSelectors({ cuts: 'data', intervals: true })`; a Boolean-rules column-generation algorithm that fixes Bland's
  rule.
- Expected: the subgroup note's `age ≥ 52` selector; with Bland pivoting the Boolean-rules default takes 6
  column-generation iterations (Dantzig: 7; rule sets, losses and bounds equal on 105 of 105 settings).

### Neural-network functions

**NF-1 spec-based cost models** (partly: `layerCost`, `networkCost`, `attentionCost`, `kvCacheBytes`, `transformerCost`,
`roofline` exist)

- Missing: `convolutionCost` with `transposed`, `outputPadding` and a weights/biases split; LayerSpec kinds
  `transposed`, `channelScale`, `add`, `concat`, `gate`; `convolutionStackCost`, `convolutionAlgorithmCosts`;
  `winogradTransforms`, `winogradTile`, `winogradRelativeError`; `attentionCost` `topK`; `kvCacheMemory` with `window`
  and `relativeToMultiHead`; `servingMemory`, `decodeThroughput`; Llama 3.1 8B and 70B constants; `adapterParameters`,
  `fineTuningMemory`, `fineTuningCompute`.
- Expected: aifn's multiply-accumulate counts and receptive fields exactly; no numbers recorded.

**NF-2 convolutional, graph and quantised layers** (partly: `pairNorm`, `dropEdge`, GATv2, stochastic rounding exist)

- Missing: `propagationStack`; `deformableConv2d`, `bilinearSample` with taps and gradient; `squash`,
  `capsulePredictions`, `dynamicRouting`; `dilatedTapCoverage`, `meanValidTaps`; `diffPool`, `attentionPool`;
  `t5RelativeBucket`, `t5RelativeBias`; `hopfieldCapacity`.
- Expected: none recorded.

**NF-3 recurrent and state-space pieces** (partly: `deltaRule`, HiPPO matrices, `lruScan`, `Hyena` exist)

- Missing: `deltaRule` `decay` (Gated DeltaNet) and `states`; `rgLru`, `mlstm`; `semiseparableMask`, `ssdCost`;
  `implicitFilter`, `convolutionMultiplies`; `hippoOnline`, `hippoWindow`, `hippoReconstruct`; parity and
  ones-until-zero tasks; `associativeRecallProbe`; `scanOrder`, `routePositions`, `sequenceDistance`, `visibleTo`,
  `neighbourPairs`.
- Expected: none recorded.

**NF-4 attention variants and masks** (partly: `sparseAttentionMask`, `attentionReach`, `maskDensity`, `linearAttention`
exist)

- Missing: `blockScores`, `selectBlocks`, `blockSparseMask`, `capturedWeight`; `linformerAttention`, `nystromAttention`;
  `angularLshBuckets`, `lshAttention`; `segmentMeans`, `rowTotalVariation`; `linearAttentionWeights`;
  `positiveRandomFeatures` (FAVOR+).
- Expected: none recorded.

**NF-10 scalar density functions on plain numbers** (open)

- Missing: number-in, number-out pdf and log-pdf for per-particle loops (`normalPdf` takes and returns tensors).
- Expected: equal to the tensor forms; P-7 measures the cost of the tensor path per call.

**NF-11 small smoothing splines, barycentric derivatives, Lebesgue function** (open)

- Missing: `makeSmoothingSpline` for 3 and 4 points (throws below 5); derivatives of the `barycentric` interpolant; the
  Lebesgue function Σⱼ |ℓⱼ(x)| on a grid (`lebesgueConstant` gives only its maximum).
- Expected (from the definition): with 3 or 4 points, λ → 0 interpolates and λ → ∞ gives the least-squares line.

**NF-12 Poincaré operations and a metric geodesic solver** (partly: `mobiusAdd`, `poincareDistance`, `expMap`, `logMap`,
`geodesic`, Lorentz maps exist)

- Missing: a geodesic solver for a given metric g(x) (the figure uses a conformal c(x) I); even-arc-length sampling of
  `geodesic` (§2).
- Expected: none recorded.

### Trainers

**TR-1 classifiers, encoders and probes** (partly: `mlpClassifier`, `featureVisualisation`, `gradCam`, `clipLoss`,
`LoRA` exist)

- Missing: `contrastiveDualEncoder` (learned temperature, zero-shot and retrieval checkpoints); `grokkingRun`;
  `lowRankFit` (Eckart-Young floor, LoRA and PiSSA init); `graphAutoencoder`; `featureVisualisation` `l2`, `clip`,
  `normalise`, `init`, and a pixel image without the sigmoid; `classActivationMap`; `gradCam` `weighting: 'grad-cam++'`.
- Expected: none recorded (250 full-batch AdamW steps by default).

**TR-2 generative models** (partly: `ganAlgorithm`, `modeCoverage`, mixture-density pieces, `AffineCoupling`, RBM
contrastive divergence exist)

- Missing: `semiSupervisedGanAlgorithm`; `semiSupervisedVaeAlgorithm` (M2); `realNvpAlgorithm`; `jemAlgorithm`; a
  deep-belief-network `dbnAlgorithm` (today's `dbnAlgorithm` is the click model); a `mixtureDensityNetwork` trainer.
- Expected: none recorded.

**TR-3 physics-informed networks** (open; loss pieces and `scrambledSobol` exist)

- Missing: `pinnTraining` (soft or hard constraints, loss balancing, residual-adaptive sampling, Fourier features,
  causal weights, Adam then L-BFGS, trainable coefficients, snapshots); `heatProblem`, `burgersProblem`,
  `poissonProblem`, `layerProblem`, `convectionProblem`.
- Expected: none recorded.

**TR-4 consistency-regularisation trainer** (open)

- Missing: `consistencyTraining` (Π-model, temporal ensembling, mean teacher, VAT, UDA, FixMatch, MixMatch, adaptive
  thresholds); `predictProbabilities`; `sharpen(p, T, { axis })`.
- Expected: FixMatch accuracies 86.5 %, 94.8 % and 84.4 % on the figure's data; the fixed threshold leaves class A
  unlabelled.

**TR-5 autoencoder runs** (open)

- Missing: `autoencoderRun` for autoencoder, VAE, CVAE, VQ-VAE and RQ-VAE with checkpoints and history.
- Expected: none recorded.

**TR-6 post-training and recommender runs** (partly: `preferenceRewardModel`, `grpoAlgorithm`, DPO/IPO/SimPO losses,
`TwoTower`, `bpr` exist)

- Missing: `toyPolicyTraining` (SFT, DPO, IPO, SimPO, GRPO over features with a frozen reference); `grpoAlgorithm` with
  a feature policy `logits(θ, x)`, decoupled clip `{ low, high }`, `advantage: { baseline, scale }` (Dr. GRPO, RLOO),
  `dynamicSampling`, and `entropy`, `kl`, `clipFraction`, `loss` in the state; `recommenderRun` (BPR, two-tower, NCF,
  item-kNN, popularity, with recall and NDCG at 10).
- Expected: none recorded.

**TR-7 continuous-depth models** (open; `ODEBlock`, `AugmentedODEBlock`, `SDEBlock` exist)

- Missing: `neuralOdeClassifier` (NODE, ANODE, ResNet, with frames and paths); `svfm`.
- Expected: none recorded.

**TR-10 joint-energy trainer and a RealNVP container** (open)

- Missing: a JEM / persistent-contrastive-divergence trainer for classifiers over `ulaKernel` chains with restarts
  (`contrastiveDivergenceAlgorithm` is RBM-only); a RealNVP stack of coupling layers (`AffineCoupling` bounds the log
  scale by tanh, aifn by 2 tanh).
- Expected: none recorded. Site: `generative-models/_shared/family-runs.ts` keeps both.

### Semi-supervised learning

**SS-1 self-training with per-round state** (partly: `selfTrainingAlgorithm` exists)

- Missing: `student`; `augment`; `keep: 'recompute'`; `evaluate` and `diagnostics: { truth }`; state `evaluateProbs`,
  `pseudoLabelError`, `unlabelledAccuracy`, `evaluateAccuracy`; full class probabilities (today the top probability
  only).
- Expected: none recorded.

**SS-3 exact graph label propagation** (partly: `harmonicLabels`, `spreadLabels`, `affinityMatrix`, `kNeighboursGraph`
exist)

- Missing: `pointAffinity` (RBF weights on a symmetrised k-NN graph, zero diagonal); `harmonicExtension` (the
  Nadaraya-Watson out-of-sample rule); `neighbourhoodGraph` rules `mutual-knn` and `b-matching`, heat weighting, and
  `edges` and `counts` outputs.
- Expected: none recorded.

**SS-4 low-density separation methods** (open; `s3vmAlgorithm` is Joachims' label switching)

- Missing: `gradientTsvmAlgorithm`, `gradientTsvmFit` (Chapelle and Zien); `entropyMinimisation`,
  `entropyMinimisationPath`; `clusterThenLabel`; `thresholdErm`, `lowDensityThreshold`; `symmetricHinge`,
  `symmetricSigmoid`, `symmetricRamp`.
- Expected: none recorded.

**SS-5 semi-supervised Gaussian EM and novelty scores** (partly: `mixturePosterior`, `gaussianEmAlgorithm`,
`gaussianMStep` exist)

- Missing: `semiSupervisedGaussianEmAlgorithm` (labelled responsibilities clamped, per-class start, `unlabelledWeight`,
  `varianceFloor`); `gaussianNoveltyScores` (minimum pooled-covariance Mahalanobis distance and its χ² p-value).
- Expected: none recorded.

**SS-6 co-training and tri-training state** (partly: `coTrainingAlgorithm`, `triTrainingAlgorithm` exist)

- Missing: co-training `perRound` per class, `tie`, `evaluate`, `test`, and state `source`, `inPool`, both views'
  probabilities, `addedWrong`, `testAccuracy`; `productOfExperts`; tri-training `redrawMissingClass`, `evaluate`,
  `diagnostics`, and state `decisions`, `pseudo`, `updated` per learner, `unlabelledAccuracy`, `pseudoLabelError`.
- Expected: none recorded.

**SS-7 constrained clustering and density-sensitive distances** (partly: `copKMeans` exists)

- Missing: the PCK rule with a penalty `weight`; `constraintClosure`; `relevantComponentAnalysis`; `rhoPathDistances`,
  `rhoPathExtend`, `rhoQueryNeighbours`, `rhoPathNodes`.
- Expected: none recorded.

**SS-10 BCa internals and YIN's d′(τ)** (open)

- Missing: `bootstrap` returning z₀ and the acceleration (computed inside the BCa branch, not returned); `yin` returning
  the cumulative-mean-normalised difference d′(τ).
- Expected: none recorded.

### Statistics, model selection, dynamics, tuning, ratings, graphs and the long tail

**SP-1 closed forms and small studies** (partly: `passAtK`, `bestOfNRankWeights`, `bestOfNKlBound`, `bestOfN` exist)

- Missing: `jamesSteinRisk`, `jamesSteinExactRisk`; `expectedNormalMaximum(J)`; `bestOfNCurve({ proxy, gold, ns })`
  (today's `bestOfNCurve` is the answer-selection curve); `trackingMetrics`; `gaussianMutualInformation`,
  `correlationForMutualInformation`; `johnsonLindenstraussEps(n, k)` (only the inverse `johnsonLindenstraussDim`).
- Expected (from the definitions in the gaps file): James-Stein risk σ²(p − (p − 2)² E[1/χ²_p(λ)]); ρ = √(1 −
  e^(−2I/d)); the best-of-n KL log n − (n − 1)/n; `johnsonLindenstraussEps` NaN when k < 24 ln n.

**SP-2 P-splines on a fixed range** (partly: `ps(x, { k, degree, order, range })`, `gam`, `gcvScore` exist)

- Missing: a one-call `pspline(x, y, { lambda | 'gcv' })` returning per-observation `leverage`, `edf`, `gcv`, `coef`,
  `evaluate`; `psplineGcvPath(x, y, logLambdas)` → `{ gcv, edf }`.
- Expected: aifn's cubic B-splines on 15 intervals of [−1, 1] with a second-difference penalty
  (`ps(x, { k: 18, range: [-1, 1] })` should give that basis).

**SP-3 simulated sample means of a bounded law** (partly: `chernoffKlBound` exists)

- Missing: `sampleMeans(key, law, n, trials)`; `empiricalTail(means, mu, thresholds, { twoSided })`; a two-sided
  `chernoffKlBound` taking a deviation t.
- Expected: none recorded.

**SP-4 Kolmogorov-Smirnov details** (partly: `statisticLocation`, `statisticSign`, `kstwo` exist)

- Missing: a public `ks2sampSf(d, m, n, { twoSided })` (`ks2Exact` is internal).
- Expected: equal to the p-value `ks2samp` reports for the same d, m, n.

**SP-5 model comparison criteria** (partly: `dic`, `pseudoBmaPlusWeights` exist)

- Missing: the `elpd` field (each model's pointwise sum) in `pseudoBmaPlusWeights`.
- Expected: elpd_k = Σᵢ pointwise[k][i].

**SP-6 a null law on exact tests** (open; optional)

- Missing: `null?: Distribution` on exact-test results such as `binomTest`.
- Expected: for `binomTest(k, n, 0.5)` the null is Binomial(n, 0.5); the site can use `binomial(n, 0.5).prob(ks)`.

**SP-7 quasi-random designs and discrepancy** (partly: `scrambledHalton`, `starDiscrepancy` exist)

- Missing: a public `randomShift(key, points)` (Cranley-Patterson); `maxGap(values)`.
- Expected (from the definition): `randomShift` adds one uniform vector modulo 1 to every point.

**LM-1 model-selection studies as methods** (partly: nested CV folds and inner scores, the paired tests, `thresholdout`,
`ladderAlgorithm`, `leaderboardAttack` exist)

- Missing: `typeIErrorStudy`, `typeIErrorReplicate`; `nestedCvInterval` (Bates, Hastie and Tibshirani);
  `selectionStudy`; `boostingAttack` and the `'exact'`, `'rounded'`, `'parameter-free'`, `'thresholdout'` mechanisms
  with `kept`/`spent`; `thresholdLearningCurve`, `optimismSweep`, `doubleDescentStudy`.
- Expected: none recorded (double-descent target (βᵀx + sin(2γᵀx))/√2 with 1/√p scaling).

**LM-2 preprocessing and calibration** (partly: `whitening`, SMOTE records, `transformedTargetRegressor`,
`temperatureScaling` exist)

- Missing: `predictDistribution` on `transformedTargetRegressor`;
  `dirichletCalibration(probabilities, labels, { lambda, mu })` (ODIR).
- Expected: none recorded.

**LM-4 Bayesian signed-rank test and SURE** (open)

- Missing: `bayesianSignedRankTest(differences, { rope, key, samples })`; `sure({ y, fit, divergence, sigma2 })`,
  `softThresholdSure(y, lambdas, sigma2)`.
- Expected (from the definition): soft-threshold SURE = −nσ² + Σ min(yᵢ², λ²) + 2σ² #{|yᵢ| > λ}.

**LM-5 spatial splitters** (open)

- Missing: `origin` on `spatialBlockSplit`; `bufferedSplit`; `nndmLeaveOneOut`; `knndm`.
- Expected: the splits of the site's `cross-validation/_shared/spatial-splitters.ts`, identical to aifn's.

**DY-1 PDE and operator-learning helpers** (open)

- Missing: `meshHeatRollout`, `messageWeights`, `heatSeriesSolution`, `evaluateSeries`, `fitPhysicsInformedMultiplier`,
  `applyModeMultiplier`, `fitFourierMultiplier`, `applyFourierMultiplier`, `ridgeMap`.
- Expected: none recorded (stable step dt ≤ 0.4 / (D max(w_left + w_right)); `'uniform'` weights 1/mean(h)²).

**DY-2 maps for chaos figures** (open)

- Missing: `sineMap(r)`; `lyapunovCurve(family, parameters, { x0, keep })`; the scalar fast path of P-1 (§3).
- Expected (from the definition): `sineMap(r)` is x ↦ r sin(πx); the logistic map's exponent at r = 4 is ln 2.

**DY-3 control and filtering builders** (open; `control.lqg` gives gains only)

- Missing: `lqgLoopAlgorithm` (a simulated LQG loop); a public `constantVelocityModel`.
- Expected (from the gaps file): process noise Q = q [[dt³/3, dt²/2], [dt²/2, dt]] per axis.

**DY-4 changepoints and alignment** (partly: `DtwOptions.cost`, `lbKeogh`, `bocpdAlgorithm`, `mapChangepoints` exist)

- Missing: a `'regression-normal-gamma'` segment kind and `laggedObservations`; `bocpdPredictiveDensity` on a grid,
  `bocpdForecast`; `runLengthRow({ convention: 'r0-is-hazard' })`; `mapChangepoints({ backtrack: true })`; `cost` on
  `lbKeogh` and `keoghEnvelope`.
- Expected: aifn's convention, r = 0 carrying mass H; otherwise none recorded.

**DY-5 stability of linear multistep methods** (open): the §4 entry.

**DY-6 anisotropic mixture truth for diffusion samplers** (open)

- Missing: per-axis or full covariances in `gaussianMixtureTruth`; `start`, `method: 'rk4'` and recorded `evaluations`
  on `diffusionSampler`.
- Expected: none recorded. Site: the DDIM samplers figure keeps `_shared/anisotropic-mixture.ts`.

**TU-2 study analysis** (open; `fanovaImportance` works on a GP surrogate of a study)

- Missing: `fanovaTable`, `greedyPortfolio`, `leaveOneTaskOut`, `portfolioLoss`, `averageRank`, `expectedMaxOfDraws`,
  `fitPowerLaw`.
- Expected: none recorded.

**TU-3 multi-fidelity Gaussian process** (open)

- Missing: `multiFidelityGp` (Kennedy and O'Hagan's autoregressive model).
- Expected: none recorded.

**RP-1 ratings and skill models** (partly: `trueskillThroughTimeAlgorithm`, `ratingAlgorithm` exist)

- Missing: `ratingAlgorithm` `initial`, `initialDeviation`, `c` (RD inflation), `kSchedule`, `provisionalDeviation`,
  `fixed`, and games per round; `ratingScaleMap`, `settlingGames`; `fixed` on `trueskillThroughTime`; `learnerModels`
  (IRT, KTM, ZILM).
- Expected: chess.com's tiered starts, Lichess's provisional RD and FIDE's K by games and rating.

**RP-2 grid worlds and mazes** (partly: `aimaGridWorld`, `makeGridWorld`, `CLIFF_WALKING_MAP` exist)

- Missing: terminals at arbitrary `{ x, y, value }` with `exitValues: 'discounted'`; y-up cell indexing or a cell map;
  `greedyRoute`; the named maps `'room'`, `'corridors'`, `'cliff'`, `'routes'`.
- Expected: none recorded.

**RP-3 switch doubly robust estimator** (open; `doublyRobust` clips weights, it does not switch)

- Missing: `switchDoublyRobust(data, target, model, { tau })`.
- Expected (from the definition): τ = ∞ gives `doublyRobust`; τ = 0 gives the direct method.

**RP-10 maximal marginal relevance; force-directed layout** (open)

- Missing: `maximalMarginalRelevance` (the §4 entry, with its expected output); a force-directed graph layout.

**GR-1 rewiring, link prediction, temporal graphs and filters** (partly: `splitEdges`, `linkPredictionScores`,
`chebyshevNodes` exist)

- Missing: `fosrRewire`, `withVirtualNode`, `memoryTrace`, `timeRespectingReach`, `staticReach`; first-kind
  `chebyshevInterpolate` (`chebyshevFilterCoefficients` samples Chebyshev-Lobatto points).
- Expected: none recorded.

**GR-2 Weisfeiler-Leman refinement across graphs** (partly: `weisfeilerLehmanJoint` exists)

- Missing: `folkloreWeisfeilerLehman2(graphs, { rounds })` →
  `{ pairColours, classes, histograms, stable, distinguishedAt }`; `subgraphBag`, `subgraphWeisfeilerLehman`.
- Expected (from the literature): 2-FWL separates two triangles from a hexagon, which 1-WL cannot. Site:
  `expressiveness-of-graph-neural-networks/_shared/wl-graphs.ts`.

**LT-1 GAMLSS with the BCCG family** (partly: `gamlssExtended('bccg')`, `fitGamlss`, `gaic`, `centiles` exist)

- Missing: `growthChart({ n })` as a simulator with truth μ(a), σ(a), ν(a) and centiles (today's `growthChart` is the
  CDC LMS table).
- Expected: the site's growth-chart fit, BCCG 22 cycles, global deviance 5739.6, df 15.0, GAIC 5769.7 (stage C).

**LT-2 residual quantiser** (open)

- Missing: `residualQuantiser`, `codePrefixTree` (only `productQuantiser` exists).
- Expected: none recorded.

**LT-3 detection helpers** (open)

- Missing: `fcosTargets`, `roiLevel`.
- Expected (from the definition, FPN): `roiLevel` = ⌊4 + log₂(√(wh)/224)⌋ clamped to [2, 5].

**LT-4 multiclass SVM and output codes** (partly: `outputCode`, `linearSvc`, the `crammerSinger` loss exist)

- Missing: `linearSvc({ multiClass: 'crammer-singer' })`; `outputCode({ code: 'exhaustive', decoding: 'loss' })`.
- Expected: none recorded.

**LT-5 non-convex thresholding** (partly: `proxScad`, `proxMcp`, `proxHardThreshold`, the SCAD and MCP penalties exist)

- Missing: the ℓ₀ penalty value λ²/2 · 1[w ≠ 0]; `hardThreshold(x, s)` keeping the s largest.
- Expected (from the definition): `hardThreshold([3, −1, 2], 2)` = [3, 0, 2].

**LT-6 spatial tree internals** (partly: `kdTree`, `ballTree`, `vpTree` nodes and `query(…, { log: true })` exist)

- Missing: `split { dim, value }`, `shell [inner, outer]` and contiguous `order` ranges on nodes; `log: 'events'` with
  `{ node, bound, action: 'descend' | 'scan' | 'prune', worst }` in visit order.
- Expected: none recorded.

**LT-7 counterfactual search records** (partly: `wachterAlgorithm`, `diverseCounterfactualsAlgorithm`,
`faceCounterfactualAlgorithm`, `growingSpheresAlgorithm` exist)

- Missing: `returnPath` on `wachterCounterfactual`; `constraints: ActionConstraints` (monotone, bounds) on Wachter and
  DiCE; `faceGraph` (ε, k-NN and KDE graphs with edges, weights and density) and `faceSearch` with thresholds and
  candidates; `growingSpheres({ record: true })` with layers, samples and evaluations.
- Expected: none recorded. Site: `interpretability/_shared/counterfactual-search.ts`.

**LT-8 smaller wishes** (partly: SMO `rho`, the candidate-elimination `vs/example` message and
`spectralClusteringEmbedding` exist)

- Missing: `newtonAlgorithm({ lineSearch: 'none' })` and stepping on after a rise; `objective` and `clipped` in
  `SmoState`; `simplexLattice`; `embedding`, `eigenvalues`, `components` in `spectralClustering` params;
  `dppAlgorithm({ phase2 })` with next-pick probabilities; `greedyMapAlgorithm` with gains; `minimalSpecialisations`;
  `labellingTable`; a fold-assignment matrix; `adjacencySequence`, `sequenceBandwidth`; `meanPropagation` on an edge
  index with sampling; `cliqueExpansion`, `hypergraphMeanPass`, `pnaAggregate`; epicycle velocity; a discrete wavelet
  cascade; a full matrix-profile distance matrix; `nextPowerOfTwo`; Zwicker's critical bandwidth; the Gittins index
  (ST-10).
- Periodic DWT alignment: `dwt(x, w, { mode: 'periodization' })` equals the site's a[k] = Σₘ h[m] x[(2k + m) mod n] for
  Haar only; db2 and db4 differ by up to 1.05 and 2.69 on a 16-sample signal, and no circular shift matches (probe
  `e-periodic-dwt.ts`). Expected: the site's alignment as an option.

**LT-11 site-composed changepoint, splitter and tree sketches** (partly: `changepointSeries`, `exactBocpd`,
`coalMiningCounts`, `vpTree`, `bocpdAlgorithm` exist)

- Missing: `nndmLeaveOneOut`, `knndm` (LM-5); `bocpdAlgorithm` over any `SegmentOps` with `maxRuns` pruning and an
  `ar-normal-gamma` kind of order p; the grid predictive, forecast and MAP backtracking (DY-4); `arRegimes` for AR(p); a
  vantage-point tree with the vantage point farthest from the centroid, kept in the inner child, with child shells (the
  engine picks the point farthest from the first and keeps only the median radius); visit-by-visit query events (LT-6).
- Expected: splits identical to aifn's (the site's are); otherwise none recorded.

## 6. Covered by 0.1.15

These can be ticked in `OMAI_ENGINE_GAPS.md`. The site has not switched to all of them yet; that is site work.

- DS-2 → `makeBlobs(key, { centers, counts, sd: number | number[], layout, separation })`; the `blobs` generator gained
  `layout`, `separation` and a cap of 1,000 centres (per-centre arrays only on `makeBlobs`).
- DS-5 → `gaussianClasses(key, { means, n, covariances, sd, separation, prevalence, classWeights })` with the exact
  shared-covariance Bayes error.
- DS-6 → `moons` knob `spacing: 'random'` (the default stays `'even'`).
- DS-7 → `makeContextualSbm(key, { sizes, pIn, pOut, order, meanDirection })`, `blockModelProbabilities`.
- DS-8 → `pinwheel`, `gaussianRing`.
- ST-8 → `adaBoostClassifier` verbs `stagedDecisionFunction`, `stagedPredict` (P-6 closes once the site switches).
- ST-9 → `cmaesAlgorithm` state `population`, `populationValues`.
- SS-2 → `linearModel({ family: 'binomial' }).predictProba`, with `pipeline`, `functionTransformer`,
  `randomFourierFeatures`.
- SS-11 → `groupDelay` (B-1; 22.5383 at order 10, 22.804 at order 9, stage B).
- LM-3 → `ridgeLoo(data, alphas, { fitIntercept })` → `{ loo, gcv, df, bestLoo, bestGcv }`.
- TU-1 → `maxValueEntropySearch`, `maxValueSamples`, `multiPointExpectedImprovement`, `expectedHypervolumeImprovement`.

Also closed in this stage:

- **Standard errors for weighted GLM fits** (`generalised-linear-models-1`, the reply's "Not checked"): `fitLinear`'s
  coefficient table with `weights` equals the site's `glmCovariance` standard errors to six decimals for Poisson, gamma
  and Gaussian fits (probe `e-weighted-glm-se.ts`).
- **TransformerLM NaN and speed** (`interpreting-transformers-1`): not reproduced on the site either (seeds 0–10, 700 to
  1,200 steps, every loss finite); one step at width 16, length 11, batch 8 takes about 2.2 ms. Close it; the site will
  refile with a seed if it recurs (`.scratch/omai-0.1.15/to-omai-transformerlm.md`).
