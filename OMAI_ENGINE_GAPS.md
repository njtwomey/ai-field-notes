# omai-engine: what it needs so the AI Field Notes can drop aifn

These are the engine (core library) gaps only, found while moving every figure's maths from aifn-compute and aifn-methods
(v0.2.10) to omai-engine 0.1.13. Rendering gaps are not here: the figures are being ported to omai-render now, and its
gaps will be listed once that port is done. The per-file evidence is `.scratch/omai-migration/gaps-full.txt` and
`MIGRATION_LOG.md`.

**For a full migration, omai-engine needs the following.** Details, signatures and the figures each unblocks are in the
sections below.

### Bugs to fix

- [ ] **B-1** `signal.groupDelay` is wrong for high-order narrow filters
- [ ] **B-2** `graph.dirichletEnergy` loses all precision at small energies (unblocks 3 files)
- [ ] **B-3** `learn/preprocessing.splineFeatures` at degree 0 with `extrapolation: 'constant'` returns zeros outside the training range (unblocks 1 files)
- [ ] **B-4** `logic/ilp.versionSpaceMembers` drops the empty hypothesis while S = {∅}
- [ ] **B-5** `decomposition.pca` throws with its default `nComponents: null`
- [ ] **B-6** `numerics/linalg.norm` on a 3-D tensor returns one norm per matrix
- [ ] **B-7** `optim.basisPursuit` (ADMM) does not converge on a 64 x 128 DCT dictionary
- [ ] **B-8** `rules` quality measure `'accuracy'` computes precision

### Speed: scalar paths too slow for slider drags

- [ ] **P-1** `dynamics` maps (tensor-valued): Lyapunov exponent, 5,000 iterates
- [ ] **P-2** `numerics/interpolate.cubicSpline` inside one EMD (N = 1,024)
- [ ] **P-3** `optim.linprog` per small program (about 10x)
- [ ] **P-4** `conv1d` and its gradient (about 3x), 300 Adam steps
- [ ] **P-5** celestial `nBodyHamiltonian` tensor force, 3 bodies, per step
- [ ] **P-6** AdaBoost per-round decisions by `revive` on truncated members, 40 checkpoints, 1,000 depth-2 trees
- [ ] **P-7** per-call overhead of scalar use: `item(dists.beta(a, b).prob(x))` on a 400-point grid
- [ ] **P-8** four elastic-net paths (diabetes)

### Found during the render port (2026-12-04)

Bugs:

- [x] **B-9** `dynamics/pde.fokkerPlanck` is wrong when the diffusion depends on x: geometric Brownian motion with μ = 0 (done in 0.1.14, site integrated 2026-12-06)
      gives mean 1.133 at t = 0.5 instead of 1 (constant-σ cases such as Ornstein–Uhlenbeck are right). The Crank–Nicolson
      density can also dip below zero (≤ 0.25% of the peak).
- [x] **B-10** `nn` ELU derivative at x = 0 is 0.5; for α = 1 it should be 1. (done in 0.1.14, site integrated 2026-12-06)
- [x] **B-11** `quantisationError(..., { qp }).clipped` for affine quantisers counts the extreme values as clipped (done in 0.1.14, site integrated 2026-12-06)
      (0.1–0.4%), apparently a float tolerance at (qmin − z)·s; symmetric quantisers are right.
- [x] **B-12** `tensor(data, shape)` ignores `shape`; `fromStorage` is needed today. (done in 0.1.14, site integrated 2026-12-06)
- [x] **B-13** `numerics/special.logNdtr`'s second derivative is NaN from x ≈ 37 on (it should be about −1e−300): a (done in 0.1.14, site integrated 2026-12-06)
      Hessian through it (BCCG's log Φ(1/(σ|ν|)) under `tensorExtendedFamily`) gets Inf entries and `eigh` fails in
      `invertSafely`. The composed BCCG clamps the argument at 30.
- [x] **B-14** `gamlssAlgorithm` in `rs` and `cg` mode starts from `extendedAlgorithm.init`, a converged joint fit at the (done in 0.1.14, site integrated 2026-12-06)
      starting λ, not from the family's starting values, so its cycle 0 is already a fit. On one growth-chart draw that fit
      sent `gamlssExtended('studentT')`'s ν to about 4e10 (global deviance 6970.6, ν intercept edf −1) where RS cycles from
      `model.start` reach 6466.8. Wanted: start the classical modes at `model.start` (or an `init: 'start' | 'fitted'` knob).

Speed:

- [ ] **P-9** `emAlgorithm` on a scalar linear-Gaussian model, 200 points: about 140 ms per iteration.
- [ ] **P-10** ODE steppers on plain arrays: a PID or pendulum simulation takes about 25 ms (3 ms hand-written).
- [ ] **P-11** `optim` gradient descent: about 27 µs per step against 3 µs for a plain loop.
- [ ] **P-12** HiPPO LegS at N = 64: 2–4× slower than aifn (about 84 ms per change).
- [ ] **P-13** a full-batch MLP step on the grokking task: about 30 ms (1,200 steps ≈ 40 s).
- [ ] **P-14** `families.tensorExtendedFamily` derivatives at n = 1000 with 3 predictors: about 5 ms a call, and a GAMLSS
      `rs` fit makes about 340 calls, so the growth-chart fit takes 2.2 s with a composed BCCG and 3.5 s with
      `gamlssExtended('studentT')` (aifn's RS: 0.24 s). The figure now fits in the stage worker.

Functions (each composed on the site for now; sketches in the rows of `.scratch/omai-migration/rows/render-*.jsonl`):

- [ ] **NF-10** scalar density functions taking and returning plain numbers (per-particle loops).
- [ ] **NF-11** `makeSmoothingSpline` for 3–4 points; barycentric interpolant derivatives and the Lebesgue function.
- [ ] **NF-12** Poincaré-disk (hyperbolic) operations; a geodesic solver for a given metric.
- [ ] **TR-10** a joint-energy-model / contrastive-divergence trainer for classifiers; a RealNVP container
      (`AffineCoupling` bounds the log-scale by tanh where aifn used 2·tanh).
- [ ] **RP-10** maximal marginal relevance re-ranking; a force-directed graph layout.
- [ ] **ST-10** Gittins index calibration.
- [ ] **LT-10** expectile GAM (LAWS) and an `additiveData` simulator with non-Gaussian families and known truths.
- [ ] **TU-10** line decimation (LTTB, min–max) for long series.
- [ ] **SS-10** `bootstrap` exposing the BCa z0 and acceleration; `yin` exposing the d′(τ) curve.
- [ ] **SS-11** `signal.groupDelay` for narrow high-order designs (see B-1).
- [ ] **ST-11** the ST-1, ST-7 and ST-2 (`fitCovering` with quantile thresholds) sketches below are composed on the site in
      `logic-and-rule-learning/_shared/prolog-text.ts`, `inductive-logic-programming/_shared/` and
      `foundations-of-logic-and-rule-learning/_shared/`; each module's comment names its request. `ilp.bottomClause` lists
      literals by input combination, not by background fact as aifn did, so the Progol figure's clause numbers moved.
- [ ] **ST-12** the rest of ST-2 is composed on the site in `logic-and-rule-learning/rule-induction/_shared/`
      (`rule-conditions`, `rule-measures`, `covering-trace`, `ripper-trace`, `c45-rules`, `corels-trace`, `associative`,
      `brl-sampler`, `subgroup-language`, `boolean-rules`, `rulefit`); each module's comment names its request. Beyond
      the ST-2 sketch: `ruleSetDescriptionLength(rules, data, { code: 'jrip' })` (the RIPPER note derives JRip's S(t, k, ρ)
      bits; omai's code differs); `bayesianRuleListAlgorithm(data, { antecedents, prior: 'letham', moves: ['move', 'add',
'remove'] })` (cardinality prior over the sizes with unused antecedents, as the BRL note derives); `columnSelectors(columns,
{ cuts: 'data', intervals: true })` (`≥`/`≤` at equal-frequency data values, `≥` then `≤` on one attribute; the
      subgroup note's `age ≥ 52`). The column-generation LPs are degenerate: only `linprog(..., { pivotRule: 'bland' })`
      gives the duals the Boolean-rules note walks through, so ST-2's algorithm should fix its pivot rule.
- [ ] **DS-9** composed on the site: `syntheticEcg(key, { n, ectopic, noise, wander })` and `syntheticBeat(length,
ectopic)` in `sparse-representations/_shared/synthetic-ecg.ts` (also used by the one-dimensional CNN note), and MIT-BIH
      record 208 vendored with its 509 beat annotations in `sparse-representations/_shared/mit-bih-208.ts` (decimated by
      omai `decimate`). Wanted: those generators, and `mitBihRecord208({ decimate })` bundled (or `beats: { sample, symbol
}[]` on `electrocardiogram`, which today is a remote asset fetched from GitHub with no annotations).
- [ ] **DS-10** `feasibilityTask(key, { n, noise })` (two class blobs joined by a corridor along a lower arc, empty middle)
      composed in `interpretability/_shared/counterfactual-search.ts`.
- [ ] **GR-2** `folkloreWeisfeilerLehman2(graphs, { rounds })` → `{ pairColours, classes, histograms, stable,
distinguishedAt }` composed on `adjacencyMatrix` in `expressiveness-of-graph-neural-networks/_shared/wl-graphs.ts`,
      beside the subgraph bags and DS-WL already composed there on `weisfeilerLehmanJoint`.
- [ ] **LT-7** what the explain searches lack, composed in `interpretability/_shared/counterfactual-search.ts`:
      `wachterAlgorithm` and `diverseCounterfactualsAlgorithm` taking `constraints: ActionConstraints` (monotone and
      bounds projected each iterate, not only `immutable`); `faceGraph(data, x, { graph: 'kde' | 'knn' | 'epsilon', epsilon,
k, cost, constraints })` → `{ edges, weights, density }` (cost f(p̃)·length with p̃ the density relative to its maximum,
      default -log p̃; actionability filters edges) and `faceSearch(graph, probability, { predictionThreshold,
densityThreshold })` → `{ index, path, cost, candidates }` (today `faceCounterfactual` has only the k-NN graph,
      length over density, and a density quantile); `growingSpheres(..., { record: true })` returning each ball and shell
      `{ inner, outer, enemies }`, the last layer's samples and the evaluations.
- [ ] **LT-11** the LM-5, DY-4, LT-6 and LT-1 sketches below and DS-9's changepoint series are composed on the site; each
      module's comment names its request. `cross-validation/_shared/spatial-splitters.ts`: `nndmLeaveOneOut`, `knndm`
      (splits identical to aifn's). `change-points/_shared/bocpd.ts`: the run-length filter over omai `segmentOps` with
      aifn's r = 0 row, probability and max-runs pruning, a grid predictive density, the forecast and MAP backtracking, and
      an AR(p) segment model with unknown noise; `change-points/_shared/series.ts`: `changepointSeries`, `arRegimes`,
      coal-mining counts. `space-partitioning/_shared/space-trees.ts`: the vantage-point tree (vantage point farthest from
      the centroid, kept in the inner child, child shells) and a visit-by-visit query over omai's k-d and ball trees.
      `generalised-additive-models/_shared/growth-chart.ts` and `gamlss-growth.stage.ts`: the growth chart and a BCCG
      `tensorExtendedFamily`. Beyond the sketches: `bocpdAlgorithm(y, ops: SegmentOps, hazard, { pruneBelow, maxRuns })`
      taking any segment model, with an `ar-normal-gamma` kind of order p.

### Functions and knobs to add

- [ ] **DS-1** Simulators with known truth for specific figures (unblocks 17 files)
- [ ] **DS-2** `blobs`: fixed centres, per-centre counts and spreads (unblocks 16 files)
- [ ] **DS-3** Tuning testbeds (unblocks 15 files)
- [ ] **DS-4** Images, glyphs and paired shapes (unblocks 11 files)
- [ ] **DS-5** Gaussian classes at given means (unblocks 8 files)
- [ ] **DS-6** `moons` with random spacing (unblocks 8 files)
- [ ] **DS-7** `contextualSbm` by edge probabilities (unblocks 8 files)
- [ ] **DS-8** Pinwheel classes and a Gaussian ring (unblocks 8 files)
- [ ] **DS-9** Time-series generators (unblocks 7 files)
- [ ] **DS-10** Classification task generators (unblocks 7 files)
- [ ] **DS-11** One-dimensional regression curves (unblocks 5 files)
- [ ] **DS-12** Data modifiers (unblocks 5 files)
- [ ] **DS-13** Sets, point clouds, molecules and graph families (unblocks 4 files)
- [ ] **DS-14** Unsupervised structure (unblocks 3 files)
- [ ] **DS-15** `seasonalSeries` level, phase and per-harmonic amplitudes (unblocks 2 files)
- [ ] **ST-1** Inductive logic programming with traces (unblocks 14 files)
- [ ] **ST-2** Rule learners with sub-step events (unblocks 11 files)
- [ ] **ST-3** A Bayesian optimisation loop with its posterior in every state (unblocks 8 files)
- [ ] **ST-4** Traces of inference and sequence algorithms (unblocks 6 files)
- [ ] **ST-5** Linear-model steps and paths (unblocks 6 files)
- [ ] **ST-6** TPE, BOHB, population-based training and fidelity schedules as runs (unblocks 6 files)
- [ ] **ST-7** Logic programming steps (unblocks 3 files)
- [ ] **ST-8** AdaBoost staged decisions (unblocks 2 files)
- [ ] **ST-9** CMA-ES population (unblocks 1 files)
- [ ] **NF-1** Spec-based cost models (pure arithmetic, safe on a drag) (unblocks 19 files)
- [ ] **NF-2** Layers and functions for convolutional, graph and quantised networks (unblocks 12 files)
- [ ] **NF-3** Recurrent and state-space pieces (unblocks 9 files)
- [ ] **NF-4** Attention variants and masks (unblocks 5 files)
- [ ] **TR-1** Classifiers, encoders and probes (unblocks 11 files)
- [ ] **TR-2** Generative models (unblocks 8 files)
- [ ] **TR-3** Physics-informed networks (unblocks 7 files)
- [ ] **TR-4** Consistency-regularisation trainer (semi-supervised) (unblocks 5 files)
- [ ] **TR-5** Autoencoder runs (unblocks 4 files)
- [ ] **TR-6** Post-training and recommender runs (unblocks 4 files)
- [ ] **TR-7** Continuous-depth models (unblocks 2 files)
- [ ] **SS-1** Self-training with per-round state (unblocks 7 files)
- [ ] **SS-2** A logistic classifier with `predictProba` (unblocks 5 files)
- [ ] **SS-3** Exact graph label propagation (unblocks 5 files)
- [ ] **SS-4** Low-density separation methods (unblocks 5 files)
- [ ] **SS-5** Semi-supervised Gaussian EM and novelty scores (unblocks 4 files)
- [ ] **SS-6** Co-training and tri-training state (unblocks 2 files)
- [ ] **SS-7** Constrained clustering and density-sensitive distances (unblocks 2 files)
- [ ] **SP-1** Closed forms and small studies (unblocks 7 files)
- [ ] **SP-2** P-splines on a fixed range (unblocks 6 files)
- [ ] **SP-3** Simulated sample means of a bounded law (unblocks 2 files)
- [ ] **SP-4** Kolmogorov-Smirnov details (unblocks 2 files)
- [ ] **SP-5** Model comparison criteria (unblocks 2 files)
- [ ] **SP-6** A null law on exact tests (unblocks 1 files)
- [ ] **SP-7** Quasi-random designs and discrepancy (unblocks 1 files)
- [ ] **LM-1** Model-selection studies as methods (unblocks 9 files)
- [ ] **LM-2** Preprocessing and calibration (unblocks 4 files)
- [ ] **LM-3** Ridge leave-one-out and GCV over a penalty grid (unblocks 2 files)
- [ ] **LM-4** Bayesian signed-rank test and SURE (unblocks 2 files)
- [ ] **LM-5** Spatial splitters (unblocks 1 files)
- [ ] **DY-1** PDE and operator-learning helpers (unblocks 3 files)
- [ ] **DY-2** Maps for chaos figures (unblocks 2 files)
- [ ] **DY-3** Control and filtering builders (unblocks 2 files)
- [ ] **DY-4** Changepoints and alignment (unblocks 2 files)
- [ ] **DY-5** Stability of linear multistep methods (unblocks 1 files)
- [ ] **DY-6** Anisotropic mixture truth for diffusion samplers (unblocks 1 files)
- [ ] **TU-1** Acquisition functions (unblocks 4 files)
- [ ] **TU-2** Study analysis (unblocks 4 files)
- [ ] **TU-3** Multi-fidelity Gaussian process (unblocks 1 files)
- [ ] **RP-1** Ratings and skill models (unblocks 4 files)
- [ ] **RP-2** Grid worlds and mazes as the figures define them (unblocks 4 files)
- [ ] **RP-3** Switch doubly robust estimator (unblocks 1 files)
- [ ] **GR-1** Rewiring, link prediction, temporal graphs and filters (unblocks 4 files)
- [ ] **GR-2** Weisfeiler-Leman refinement across graphs (unblocks 3 files)
- [ ] **LT-1** GAMLSS with the Box-Cox Cole-Green family (unblocks 2 files)
- [ ] **LT-2** Residual quantiser (unblocks 2 files)
- [ ] **LT-3** Detection helpers (unblocks 2 files)
- [ ] **LT-4** Multiclass SVM and output codes (unblocks 1 files)
- [ ] **LT-5** Non-convex thresholding (unblocks 1 files)
- [ ] **LT-6** Spatial tree internals (unblocks 1 files)
- [ ] **LT-7** Counterfactual search records (unblocks 1 files)
- [ ] **LT-8** Smaller wishes from fully migrated files

---

## Context

The AI Field Notes site (`ml-concepts` repository) has about 1,800 figure files whose maths ran on the old aifn engine
(`aifn-compute` and `aifn-methods` v0.2.10). Each file was migrated to `omai-engine` 0.1.13 where omai had the method, and
most migrated files were checked in node against the aifn result on the same inputs. Where omai lacked something, the
migrating agent left that piece on aifn and wrote down the gap, usually with an API sketch. The site still draws with
`aifn-render`, so aifn-render's worker (`useComputed({ mode: 'worker' })` with `call('module/export', ...)`) and its layers
(`Density`, `Mass`, `supportOf`, `GridView`, `TreeView`) still expect aifn modules, tensors and distributions. Porting the
site to omai-render is a separate decision and is not part of this brief.

292 files have a gap: 118 files where nothing could move to omai and 174 files where some maths still runs on aifn. This brief
merges their sketches into one request list, puts omai defects and slow paths first, and orders the requests by how many
files each unblocks. The per-file list is `.scratch/omai-migration/gaps-full.txt` (one row per file: the gap, the
sketch and the migration notes), and `MIGRATION_LOG.md` in the ml-concepts repository has the full log. Paths below are
shortened to `note-slug/File.tsx`; a `_shared/` file is a helper shared by the notes of one chapter. A request's file
count includes files that need other requests as well; a file is "unblocked" when every request it lists is met.

## 1. Bugs found

Each item states the input, the expected result and what omai 0.1.13 returns. The figures work around all of them.

**B-1. `signal.groupDelay` is wrong for high-order narrow filters.** Input: a Chebyshev type II low-pass of order 10 with
cutoff 0.05π (designed with omai's `cheby2`, output `'ba'`), group delay at ω = 0. Expected 22.54 samples, the value of
τ(ω) = Re{Σ n b[n] e^(−iωn) / B(e^(iω))} − Re{Σ n a[n] e^(−iωn) / A(e^(iω))} and of the pole-zero sum. omai returns 1.28.
At order 9 omai gives 25.3 against 22.8. The scipy form (one polynomial `b * reverse(a)`) loses precision when the poles
crowd the unit circle. Fix: evaluate numerator and denominator separately as above, or compute from `zpk`. The site keeps
a hand-written group delay in `filters/_shared/design.ts` for `IirDesignExplorer` and `GroupDelayDemo`.

**B-2. `graph.dirichletEnergy` loses all precision at small energies.** It computes xᵀLx. Once the energy falls below
about 1e-16 of ‖H‖², the result is rounding noise: on a planted-partition graph propagated to depth 64 with p_out = 0.15
the relative error reaches 1e12 against energies near 1e-29. Expected: the edge sum Σ_(i,j) w_ij ‖x_i − x_j‖², which is
non-negative and accurate at any scale. Also wanted: a `normalisation: 'gcn'` option giving
½ Σ_(i≠j) Ã_ij ‖h_i/√d̃_i − h_j/√d̃_j‖² with Ã = A + I. Unblocks **3** files (1 with nothing on omai): `_shared/communities.ts`, `oversmoothing/SmoothingDepth.tsx`, `residual-and-jumping-knowledge-graph-networks/DepthRemedies.tsx`.

**B-3. `learn/preprocessing.splineFeatures` at degree 0 with `extrapolation: 'constant'` returns zeros outside the
training range.** Expected (aifn and scikit-learn `SplineTransformer`): below the minimum the first bin's feature is 1;
above the maximum the last bin's feature is 1. omai returns 0 for every feature on both sides, so a bins encoding falls
back to the intercept outside the data. All other degree, knot and extrapolation settings agree with aifn to 3e-12. Fix:
evaluate the basis at the clamped value for every degree. Unblocks **1** file: `numeric-encoding/NumericEncodingFit.tsx`.

**B-4. `logic/ilp.versionSpaceMembers` drops the empty hypothesis while S = {∅}.** Input: candidate elimination on a
four-attribute table before any positive example (S = {∅}, G = {⟨?, ?, ?, ?⟩}). Expected 109 members, ∅ included, with
∅ voting negative on every instance. omai returns the 108 others. `concept-learning-and-version-spaces/versionSpace.ts`
adds ∅ back.

**B-5. `decomposition.pca` throws with its default `nComponents: null`.** `pca.fit(x)` throws "configuration is outside
the method's space". Expected (scikit-learn `n_components=None`): keep min(n, d) components. The site passes
`nComponents` explicitly (`principal-component-analysis/PcaProjectionExplorer.tsx`).

**B-6. `numerics/linalg.norm` on a 3-D tensor returns one norm per matrix.** Expected (numpy and torch with
`axis=None`, `ord=None`): the 2-norm of the flattened tensor, a scalar. omai returns a vector of per-matrix norms. If
the batched form is intended, document it and accept `axis: null` for the flat norm. `fourier-neural-operator/FnoBurgers.tsx`
flattens first.

**B-7. `optim.basisPursuit` (ADMM) does not converge on a 64 x 128 DCT dictionary.** After 20,000 iterations (2 s) the
solution has 113 entries above 1e-6, where a basic solution has at most 64. The same problem as a linear program solves
in about 50 ms with omai's interior point. Wanted: a convergence report that says so, and
`basisPursuit(D, y, { method: 'admm' | 'linprog' })`. `basis-pursuit/SparseDenoising.tsx` calls `linprog` directly.

**B-8. `rules` quality measure `'accuracy'` computes precision.** omai's `'accuracy'` is p / (p + n). In rule learning
(Fürnkranz and Flach) rule accuracy is (p + N − n) / (P + N), and precision is the name for p / (p + n). Rename the
existing measure to `'precision'` and add `'rule-accuracy'` (request ST-2). Seen in `rule-quality-measures/CoverageSpace.tsx`
and `sequential-covering/CoveringStepper.tsx`.

## 2. Performance

Measured in node on the figures' own inputs, omai 0.1.13 against aifn 0.2.10. Each row is a path a figure runs on a
slider drag or a release, so the slowdown decides whether the figure can move.

| ID  | Path                                                                                               | omai                     | aifn       | Figures                                                                         |
| --- | -------------------------------------------------------------------------------------------------- | ------------------------ | ---------- | ------------------------------------------------------------------------------- |
| P-1 | `dynamics` maps (tensor-valued): Lyapunov exponent, 5,000 iterates                                 | 67 ms                    | 0.14 ms    | `PlaneMaps`, `BifurcationDiagram` (run on every r drag)                         |
|     | bifurcation diagram                                                                                | 222 ms                   | 14 ms      |                                                                                 |
|     | Hénon orbit, 30,000 points / its Lyapunov spectrum                                                 | 164 / 135 ms             | 57 / 13 ms |                                                                                 |
| P-2 | `numerics/interpolate.cubicSpline` inside one EMD (N = 1,024)                                      | 354 ms                   | 2 ms       | `time-frequency/_shared/emd.ts` (EEMD and CEEMDAN run dozens)                   |
|     | `vmdAlgorithm` via `trace.iterate`, K = 5, 150 iterations                                          | 134 ms                   | 15 ms      | `VmdExplorer` (reruns on every step)                                            |
| P-3 | `optim.linprog` per small program (about 10x)                                                      | 100 ms per drag at n = 8 | 25 ms      | `growth-function-and-sauer-shelah-lemma/ProjectionCount.tsx`                    |
|     | 1,024 separability programs                                                                        | 0.5 s                    | 0.1 s      | `massarts-finite-class-lemma/MassartBound.tsx`, `RademacherEstimate`            |
|     | `rademacherAlgorithm`, 20,000 draws (copies its suprema list every step)                           | 0.75 s                   | 0.08 s     | `measuring-capacity-empirically/RademacherEstimate.tsx`                         |
| P-4 | `conv1d` and its gradient (about 3x), 300 Adam steps                                               | 1.2 s                    | 0.4 s      | `one-dimensional-convolutional-networks/EcgFilterBank.tsx` (8 s at 2,000 steps) |
| P-5 | celestial `nBodyHamiltonian` tensor force, 3 bodies, per step                                      | 6 to 10x slower          |            | `part-9-curiosities/_shared/gravity.ts`, `restricted.ts` keep a closed form     |
| P-6 | AdaBoost per-round decisions by `revive` on truncated members, 40 checkpoints, 1,000 depth-2 trees | 4.4 s                    | 1.25 s     | `margin-theory-of-boosting/BoostingMargins.tsx` (fix: ST-8)                     |
|     | same, 300 stumps                                                                                   | 1 s                      | 0.3 s      | `weak-and-strong-learnability/WeakToStrong.tsx`                                 |
| P-7 | per-call overhead of scalar use: `item(dists.beta(a, b).prob(x))` on a 400-point grid              | 20 ms (about 100x)       |            | `bayesian-statistics/_shared/beta.ts`                                           |
|     | scalar `logP` / `logRatio` per call                                                                | 1 µs                     | 0.05 µs    | `density-ratio-estimation/_shared/ratio.ts`                                     |
|     | one `grad` call (30 SGD passes at B = 10)                                                          | 90 µs (52 ms)            | (22 ms)    | `logistic-regression/logistic.ts`                                               |
| P-8 | four elastic-net paths (diabetes)                                                                  | 0.5 s                    | 15 ms      | `regularisation/_shared/diabetes.ts`                                            |
|     | group lasso: no path, 71 independent fits                                                          | 66 ms                    | 7 ms       | `structured-sparsity-penalties/GroupLassoPaths.tsx`                             |
|     | NMF multiplicative and HALS updates, 150 sweeps                                                    | 0.3 s                    | 0.12 s     | `non-negative-matrix-factorisation/NmfGlyphsExplorer.tsx`                       |
|     | sparse random projection, n = 150, d = 3,000 (matrix built densely)                                | 3.8 s                    | 2.5 s      | `random-projections/RandomProjectionExplorer.tsx`                               |
|     | InfoNCE / NWJ bounds on [N, N] scores, N = 512, per drag / grid                                    | 0.7 / 2.7 s              | 0.26 / 1 s | `mutual-information-maximisation/MiBounds.tsx`                                  |
|     | `ilp.metagol` on grandparent with invention, 3 to 4 clauses                                        | 850 ms                   | 40 ms      | `predicate-invention/InventionCompare.tsx`                                      |
|     | dense MDP backup per value-iteration sweep (11 x 11 maze, slip 0.3)                                | 10 ms                    | 1.5 ms     | `solving-a-maze/MazePlanner.tsx`                                                |
|     | 2-D KDE log density on the figure grid                                                             | 73 ms                    | 16 ms      | `counterfactual-explanations/CounterfactualExplorer.tsx`                        |
|     | binomial cross-entropy surface, 81² x 200 terms                                                    | 140 ms                   | 80 ms      | `logistic-regression/datasets.ts`                                               |
|     | matching pursuit recompute                                                                         | 15 to 30 ms              | 2 to 12 ms | `matching-pursuit/PursuitOnSignal.tsx`                                          |
|     | `sincInterpolate`, 900 samples at 600 times                                                        | 17 ms                    | 7 ms       | `temporal-synchronisation/SyncByCrossCorrelation.tsx`                           |
|     | matrix-profile `selfJoin`, n = 600, m = 40                                                         | 2.5 ms                   | 1 ms       | `matrix-profile/_shared/matrix-profile.ts`                                      |
|     | `quad` per-interval overhead, 121 budgets                                                          | 85 ms                    | 45 ms      | `viscous-spreading-of-an-accretion-ring/ring.ts`                                |
|     | 10 x 10-fold CV of two decision trees                                                              | 285 ms                   | 121 ms     | `is-one-classifier-better-than-another/_shared/equalLearners.ts`                |

Requested fast paths:

```ts
// P-1, omai-engine/dynamics: plain-number maps beside the tensor ones
type ScalarMap = { f(x: number): number; derivative(x: number): number }
type VectorMap = { f(x: Float64Array): Float64Array; jacobian(x: Float64Array): Float64Array /* row-major d x d */ }
orbit(map: ScalarMap | VectorMap, x0: number | Float64Array, { n, transient }): Float64Array
cobweb(map: ScalarMap, x0, { n }): Float64Array
bifurcationDiagram(family: (r: number) => ScalarMap, rs: ArrayLike<number>, { x0, transient, keep }): Float64Array
lyapunovExponents(map: ScalarMap | VectorMap, x0, { n, transient }): Float64Array   // analytic jacobian, no jacfwd per step
lyapunovCurve(family: (r: number) => ScalarMap, rs: ArrayLike<number>, { x0, transient, keep }): Float64Array
sineMap(r: number): ScalarMap                                                         // x -> r sin(pi x), missing today
// P-2, omai-engine/numerics/interpolate: plain-array spline values
cubicSplineValues(x: ArrayLike<number>, y: ArrayLike<number>, at: ArrayLike<number>,
  boundary: 'not-a-knot' | 'natural' | 'clamped'): Float64Array
// P-2: vmdAlgorithm steps without per-step copies of every spectrum
// P-3: a fast separability test for small LPs (or learn: labellingTable(points, cls): { labellings, realised, count, shattered }),
//      and rademacherAlgorithm keeping its suprema in a growing typed array
// P-8: groupLassoPath(x, y, groups, { alphas }) with warm starts; sparse random projections built sparse
```

## 3. Already there: the site needs to adopt it

These rows ask for nothing new, or for less than they say: omai has the piece, and the site still has to move.

- `monteCarloBiasVariance` with a `kNeighboursRegressor` learner covers the bias-variance studies of
  `consistency-of-learning-algorithms/NeighbourConsistency.tsx` and `minimax-rates-for-nonparametric-regression/KnnRates.tsx`.
  Only the old worker blocked them; the omai-render port moves them to its worker.
- `is-one-classifier-better-than-another/_shared/twoSample.ts`: `ClassifierField` can draw the null law with
  `toFlat(dists.binomial(nTest, 0.5).prob(ks))` and switch to `binomTest(k, n, 0.5, { alternative: 'greater' })`. SP-6 is
  optional.
- `selecting-and-assessing-a-model/SelectAndAssess.tsx`: `kFold(10, { shuffle })`, `gridSearchCV`, `nestedCrossValidation` and
  `oneStandardErrorRule` cover the CV; only the P-spline (SP-2) is missing.
- `generality-ordering-and-refinement/HasseSearch.tsx`: consistency and coverage can use `coversInstance` now (the search
  itself is ST-1).
- Semi-supervised helpers (`_shared/figure-helpers.tsx`, `_shared/models.ts`, `_shared/consistency-runs.ts`,
  `generative-semi-supervised-learning/SemiSupervisedEm.tsx`): `kernels.randomFourierFeatures` (the same √(2/D) cos(xW + b)
  map), `linearModel({ family: 'binomial', alpha })`, `moons`, `blobs`, `random.multivariateNormal` and
  `data.semiSupervisedSplit` exist. These files wait on SS-1, SS-5 and TR-4 and on the owner's decision about prose that
  quotes seeded numbers.
- `part-9-curiosities/_shared/gravity.ts`: `nBodySystem(masses)` with `symplecticStep` / `symplecticAlgorithm` and
  `STORMER_VERLET` reproduce aifn's leapfrog bit for bit. The file moves when its user `periodic-three-body-orbits/orbits.ts`
  does (P-5 is the only engine item).
- `widgets/distribution-specs.ts`: `DistributionExplorer` can take `cdf`, `prob`, `mean` and `variance` from `spec.law` now;
  only the old render layers kept the aifn `Univariate`; the omai-render port removes that.
- Users of `bayesian-statistics/_shared/beta.ts` and `density-ratio-estimation/_shared/ratio.ts` can call the vector forms
  (`dists.beta(a, b).prob(grid)`) once per grid instead of scalar calls per point (P-7).

## 4. Requests

Grouped by theme; themes and the requests inside them are ordered by the number of files they unblock. Every dataset
request is a generator run through `data.generate(gen, { knobs, key })` that carries its truth, unless it says otherwise.
Every stepped request is an `Algorithm` for `trace.iterate` / `session`, one step per unit the figure plays, with step
keys from `foldIn(stepsKey, t)`.

### Datasets and knobs (109 files)

**DS-1. Simulators with known truth for specific figures.** One generator each; the knobs and truths are the ones the
figures expose.

```ts
// omai-engine/datasets
weibullPhSurvival({ n, coefficients, shape, scale, censoringRate, followUp, round })
  // Weibull PH event times, a 0/1 treatment and a normal feature, exponential censoring capped at followUp
  // -> { x [n, p], time, event, latent }, truth { coefficients, shape, scale, survival(x, times): number[] }
  //    S(t | x) = exp(-(t / scale)^shape * exp(x beta))
learnerResponses({ students, items, attempts, difficultySpread, inflation: Record<string, number>, baseRate })
  // truth { ability, difficulty, conditionCount, structural }
ratingPopulation({ players, rounds, gamesPerRound, spread, matchmaking: 'rating' | 'random' })
focalPlayer({ games, start, path: { kind: 'step' | 'drift' | 'random-walk' | 'constant', ... },
  opponents: 'close' | 'field', pause? })
plantedSubgroups({ n })   // age, smoker, sex, region, exercise, BMI, income; outcome and cost
  // truth { main: Description, secondary: Description }
parallelWaves({ n, offset, amplitude, frequency, noise })        // truth.latents.style
bishopInverse({ n, noise })                                     // truth.forward: t -> t + 0.3 sin(2 pi t)
modularArithmetic({ p, op: '+' | '-' | '*' | '/', fraction })   // truth.fourierBasis [p, p]
lowRankTarget({ size, decay: number | 'low-rank-plus-noise' })
periodicGaussianField(key, count, { modes, alpha, tau? }): FourierSeries1d[]   // N(0, s^2 (-Laplacian + 25 I)^(-alpha)) as { mean, cos, sin }
heatOperator gains prior: 'decay' | { kind: 'gaussian', modes: 15, alpha }    // aifn's prior beside N(0, (amplitude / k)^2)
coverageProblem({ prompts, strategies, density })  // with solveProbabilities
syntheticPreferences({ n, dim, gold, noise: 'gumbel' | 'none', temperature })
  // -> { chosen, rejected, goldChosen, goldRejected }
contextualBandit({ n, actions, features, loggingSharpness, exploration, targetSharpness, modelError, modelBias })
  // truth { meanRewards, logging, target, rewardModel [n, K], trueValue, loggingValue }
logBandit(key, problem): { actions, propensities, rewards }
implicitFeedback({ users, items, factors, density })   // truth: latent preferences; per-user held-out split
odeFailureCase({ kind: 'splitting' | 'crossing' | 'scaling', n })   // -> { x0, xT, times }
discInRing({ n }); reflection({ n })
```

Must reproduce the aifn generators' laws and truths named in the comments (the figures' captions state them). Unblocks **17** files (11 with nothing on omai): `stochastic-vector-field-mixtures/SvfmExplorer.tsx`, `neural-ordinary-differential-equations/NeuralOdeExplorer.tsx`, `cox-proportional-hazards/CoxExplorer.tsx`, `zero-inflated-learner-models/ZeroInflatedLearnerExplorer.tsx` and 13 more.

**DS-2. `blobs`: fixed centres, per-centre counts and spreads.** scikit-learn's `make_blobs` with arrays.

```ts
// omai-engine/datasets: blobs knobs
{
  n: number
  centers: number | number[][]      // a count (raise the cap from 50 to 1,000) or explicit rows
  counts?: number[]                  // rows per centre (sklearn n_samples list); overrides n
  sd?: number | number[]             // per-centre standard deviation
  layout?: 'box' | 'polygon'         // 'polygon': K centres on a regular polygon ...
  separation?: number                // ... with this distance between neighbours, in units of sd
}
```

Must reproduce, for example, three centres on a circle of radius 3 at 120° with sd 0.8 (k-means), four centres with counts
[60, 60, 50, 40] and sd [0.8, 1.1, 0.7, 0.5] (GMM), and 100 groups (grouped splits). Unblocks **16** files (5 with nothing on omai): `data-setups/GroupedSplit.tsx`, `background-check/BackgroundCheckPlane.tsx`, `grouped-cross-validation/RecordOrSubject.tsx`, `semi-supervised-assumptions/AssumptionMethods.tsx` and 12 more.

**DS-3. Tuning testbeds.**

```ts
// omai-engine/datasets
forrester({ fidelity: 'high' | 'low', a = 0.5, b = 10, c = -5 }): TestFunction
  // low fidelity: a f(x) + b (x - 0.5) - c, with its minimisers and minimum on [0, 1]
svmTuningSurface({ noise }): TuningSurface & { logC: number[], logGamma: number[], error: number[][], spread: number[][], minimum: number }
  // space dict({ logC: real(-2, 3), logGamma: real(-3, 2) }); mean(params) bilinear in the 21 x 21 table;
  // evaluate(params, key) adds N(0, noise^2)
tuningTables(): { tasks, logC, logGamma, error /* [T, 21, 21] */, spread, configurations, table /* [441, T] */ }
learningCurves({ n, budgets, crossing, noise, shape: 'power' | 'exponential' | 'mixed' })
  // truth { values, clean, final, best }
learningCurveSurface({ space, crossing, noise, maxBudget }): { at(params, budget, key): number, final(params): number }
```

Must reproduce aifn's tables and curve families exactly (the SVM table is data). Unblocks **15** files (6 with nothing on omai): `_shared/svmSurface.ts`, `grid-search/GridSearchSurface.tsx`, `tuning-a-support-vector-machine-by-bayesian-optimisation/SvmBoWalkthrough.tsx`, `constrained-bayesian-optimisation/FeasibleImprovement.tsx` and 11 more.

**DS-4. Images, glyphs and paired shapes.**

```ts
// omai-engine/datasets
digitFont(): Tensor                          // [10, 7, 5] of 0/1, the font table now private to digitGlyphs
digitGlyphs gains { size: 'font' /* native 5 x 7, 35 features */, jitter: 0, flip, perClass /* balanced, digit order */ }
noisyDigits({ perClass, flip, noise })      // over the 5 x 7 font
strokeGlyphs({ n, size, p, noise })         // union of horizontal, vertical and diagonal strokes, each with probability p
  // truth.latents { strokes [n, nStrokes] }, truth.extra { parts [nStrokes, size^2] }
shapeTexture({ size: 16, perClass, shapes, textures, pairing: 'matched' | 'conflict', restyle, noise })
  // discs, squares and crosses; solid, striped or checked fills; truth { shape, texture } per image
renderShapes(size, items: { shape, texture, x, y, radius }[], { noise, key }): Float64Array
pairedShapes({ n, heldOut, include, size, noise, pixelNoise })
  // -> { a: Tensor [n, pixels], b: Tensor [n, tokens] }, truth { combination, heldOut }
// omai-engine/datasets/outlines
fontVectors(): { fonts, glyphs: (GlyphLayout & { advance: number })[], width, values, display: string, handle: number, anchor: number }
glyphContoursOf(vector: ArrayLike<number>, glyph: GlyphLayout): { x: Float64Array; y: Float64Array }[]
```

Must reproduce the aifn renderings pixel for pixel (the figures' tiles and receptive fields assume 5 x 7 and 16 x 16).
Unblocks **11** files (3 with nothing on omai): `paired-data-curation/ScoreFiltering.tsx`, `clip/ClipExplorer.tsx`, `manifold-of-fonts/FontManifold.tsx`, `non-negative-matrix-factorisation/NmfGlyphsExplorer.tsx` and 7 more.

**DS-5. Gaussian classes at given means.**

```ts
// omai-engine/datasets
gaussianClasses({
  n: number | number[]
  means?: number[][]; covariances?: number[][][]; sd?: number
  separation?: number      // rescale the means about their centroid so the closest pair is d' apart (Mahalanobis)
  prevalence?: number; classWeights?: number[]
}) // ClassificationData; truth { posterior(x), score(x) /* Bayes log-odds */, bayesError /* exact for a shared covariance */ }
```

Must reproduce aifn's `gaussians`, including the exact Bayes error, and accept `data.withLabelNoise`. Unblocks **8** files: `nearest-neighbour-consistency/NearestNeighbourLimit.tsx`, `margin-bounds/MarginDistribution.tsx`, `repeated-and-monte-carlo-cross-validation/RepeatAverages.tsx`, `grouped-cross-validation/RecordOrSubject.tsx` and 4 more.

**DS-6. `moons` with random spacing.** `moons` gains `spacing: 'even' | 'random'` (uniform arc angles, aifn's default
here; omai's even spacing changes the semi-supervised figures' behaviour). Unblocks **8** files (6 with nothing on omai): `label-spreading/NoisyLabels.tsx`, `low-density-separation/DensityPathDistance.tsx`, `_shared/figure-helpers.tsx`, `transductive-support-vector-machine/TransductiveMargin.tsx` and 4 more.

**DS-7. `contextualSbm` by edge probabilities.**

```ts
// omai-engine/datasets: contextualSbm knobs
{ sizes: number[], pIn: number, pOut: number,     // override degree and lambda; pOut > pIn allowed
  order: 'blocks' | 'random', meanDirection: 'axis' | 'random' }   // 'axis': class mean e_y (mu along one axis)
blockModelProbabilities({ classes, blockSize, degree, homophily }): { pIn: number, pOut: number }
```

Must reproduce aifn's `contextualBlockModel`: blocks of 40 in order, features e_y + noise. Unblocks **8** files (1 with nothing on omai): `semi-supervised-node-classification/FewLabelNodes.tsx`, `_shared/communities.ts`, `oversmoothing/SmoothingDepth.tsx`, `residual-and-jumping-knowledge-graph-networks/DepthRemedies.tsx` and 4 more.

**DS-8. Pinwheel classes and a Gaussian ring.**

```ts
pinwheel({ n, arms, noise, twist }) // ClassificationData, arm = class; radius U[0.4, 2.4), angle 2 pi j / a + twist * rho, isotropic noise
gaussianRing({ n, modes, radius, sd }) // truth { centres } for mode-coverage readouts
```

omai's `pinwheelDensity` is a different shape and has no labels. Unblocks **8** files (3 with nothing on omai): `vector-quantised-variational-autoencoder/CodebookCollapse.tsx`, `vector-quantised-variational-autoencoder/VqVaeTraining.tsx`, `residual-quantised-variational-autoencoder/ResidualStages.tsx`, `residual-quantised-variational-autoencoder/SemanticIdMap.tsx` and 4 more.

**DS-9. Time-series generators.**

```ts
arRegimes({ n, changepoints: number[], regimes: number[][] /* AR coefficients, cycled per segment */, sigma, burnIn })
  // lags carried across boundaries; truth.latents.segment Int32Array [n], per-segment coefficients
sinusoids gains { sampling: 'even' | 'uneven' | 'gaps', gapFraction, gaps, span }
delayedPair({ n, radius, frequency, delay, gain, noise })
  // x AR(2) with a pole pair at (radius, frequency); y = gain [1/4, 1/2, 1/4] * x delayed + white noise
  // truth.extra { delay, transfer, crossSpectrum(f), coherence(f) }
motifSeries({ n, m, motifs: number[], discord: number, sd })
  // random walk, 1.5-period sine motif of length m at fixed starts, 30-sample fast-sine discord; truth { motifStarts, discordStart }
syntheticEcg({ n, rate, ectopic, noise, wander })   // truth { clean, beats: { start, ectopic, rPeak }[] }
syntheticBeat(length, ectopic): number[]
mitBihRecord208({ decimate }): { signal: TimeSeriesData; beats: { sample: number; symbol: string }[] }  // or annotations on electrocardiogram
changepointSeries gains { meanGap, minJump, minRatio, kind: 'ar-regimes', coefficients: [0.9, -0.7] }
coalMining()   // yearly disaster counts 1851-1962, vendored
```

Unblocks **7** files (2 with nothing on omai): `_shared/heartbeat.ts`, `time-series-windowing/WindowLayout.tsx`, `time-series-sampling-and-alignment/ResampleGaps.tsx`, `time-series-sampling-and-alignment/SyncByCrossCorrelation.tsx` and 3 more.

**DS-10. Classification task generators.**

```ts
checkerboard({ n, cells: 3, noise })                    // truth.score, bayesError
classifierLogits({ n, classes, separation, temperature, bias })
  // true logits z ~ N(0, s^2 I), labels from softmax(z), x = reported logits T z + b; truth.extra.trueProbabilities
quantileModelOutputs({ n, noise, heteroscedastic, scale, homoscedastic, alpha })   // truth.extra { prediction, lower, upper }
xor gains kind: 'blobs' | 'uniform'                    // 'uniform': U[-1, 1]^2 labelled by sign
twoViewClasses({ n, dependence })                      // views a, b in [-1, 1]^2; truth.extra { viewBayesError }
lineThresholdProblem({ kind: 'clusters', separation } | { kind: 'uniform', boundary })
  // { domain, bayes, bayesRisk, risk(t), density(x), cdf, quantile, sample(key, { unlabelled, perClass }) }
feasibility({ n, corridor?, noise? })                  // two blobs joined by a dense lower corridor, empty centre
```

Unblocks **7** files (1 with nothing on omai): `classifier-calibration/ReliabilityMapsExplorer.tsx`, `conformal-prediction/ConformalExplorers.tsx`, `_shared/ClassifierDashboard.tsx`, `when-unlabelled-data-helps/ThresholdCurves.tsx` and 3 more.

**DS-11. One-dimensional regression curves.**

```ts
curve({ fn: (x: number) => number, range: [a, b], design: 'uniform' | 'sorted' | 'grid' | 'gapped', n, noise })
stepCurve gains variant 'sign' (sgn on [-2, 2]); bumpCurve({ n, noise })   // exp(-8 x^2) on [-1, 1]
sineCurve gains range; cubicCurve({ n, noise, range })
glmCurve gains range and mean: 'exp-linear' | 'curve1d-gamma'           // aifn's gamma case on [0, 1]
interactionTask({ n, interaction /* -5..5 */, noise })
  // x ~ U(-1, 1)^3; f(x) = sin(pi x0) + x1^2 + x2 / 2 + interaction x0 x1
linearRegression({ n, weights: number[], noise })   // X standard normal, y = X w + noise
```

Unblocks **5** files (2 with nothing on omai): `numeric-encoding/NumericEncodingFit.tsx`, `encoding-targets/TransformedTargetFit.tsx`, `feature-construction/ConstructedFeatures.tsx`, `generalised-cross-validation/GcvAgainstLoo.tsx` and 1 more.

**DS-12. Data modifiers.**

```ts
// omai-engine/data
shuffle(data: LearnData, key: Key): LearnData
generate(gen, { knobs, key, prevalence?: number })        // or a resample(data, { prevalence }, key) transform
linearTransform(matrix: number[][])                       // modifier: x -> x A, truth carried through
withLabelNoise accepts any LearnData (records the flipped rows), not only a Generated dataset
inputJitter({ sd, copies })(data, key): LearnData
featureDropout({ rate, copies, mask: 'bernoulli' | 'uniform' })(data, key): LearnData
```

Unblocks **5** files (1 with nothing on omai): `_shared/ClassifierDashboard.tsx`, `noisy-student/NoisyStudentGenerations.tsx`, `logistic-regression/datasets.ts`, `k-means/blobs.ts` and 1 more.

**DS-13. Sets, point clouds, molecules and graph families.**

```ts
numberSets({ count, minSize, maxSize, high })    // truth targets { sum, max, variance /* population */ } per set
shapeClouds({ count, points, noise, rotate })    // circle, square, triangle; scale U[0.8, 1.2]; clouds [B, K, 2] with labels
smallMolecules({ count })                        // scaffolds chain / ring5 / ring6; truth per-atom contributions and polar-pair term
moleculeGraph(m): { edges /* with bond order */, x /* [atoms, ATOM_FEATURES] */ }
countFingerprints(mols, radius, vocabularyFrom?): { counts, vocabulary }   // omai-engine/text or chem; Morgan-style
graphFamilies({ count, minNodes, maxNodes })     // cycles, stars, random recursive trees in turn; family and size labels
```

Unblocks **4** files: `deep-sets/deep-sets-run.ts`, `point-cloud-networks/pointnet-run.ts`, `molecular-property-prediction-with-graph-networks/molecule-run.ts`, `graph-pooling-and-readout/readout-run.ts`.

**DS-14. Unsupervised structure.** `swissRoll` gains `height` (default 21; the figure uses 8).
`factorCovarianceData` gains `loadings: 'gaussian' | 'blocks'` (1 + 0.25 i on the block's factor, 0.3 on the next) and
`uniquenesses: 'random' | { geometric: [0.05, spread] }`, with truth.extra { loadings, uniquenesses }.
`cocktailParty({ n, noise })`: sources sin 2t, sgn sin 3t and (1.7 t mod 2) − 1 on t ∈ [0, 8), mixing entries
U[0.2, 1.2], x [n, 3] and truth { t, sources, mixing } (or `mixedSources` gaining `kind: 'cocktail'` and a uniform mixing
range). Unblocks **3** files: `independent-component-analysis/CocktailPartyExplorer.tsx`, `factor-analysis/FactorAnalysisExplorer.tsx`, `locally-linear-embedding/ManifoldExplorer.tsx`.

**DS-15. `seasonalSeries` level, phase and per-harmonic amplitudes.**

```ts
seasonalSeries knobs gain { level = 10, phase: 'random' | number, amplitudes?: number[] /* per harmonic, overrides the random draw */ }
// y = level + trend t + sum_h A_h sin(2 pi h t / P + phase) + noise
```

Must reproduce stores at levels 1000, 120 and 12 and weekly harmonics [1, a2] at phase 0. Unblocks **2** files: `series-normalisation/NormaliseSeries.tsx`, `date-and-time-features/WeekdayFeatures.tsx`.

### Step-level state for stepped algorithms (56 files)

The figures play these methods one event at a time. omai's algorithms step at a coarser unit (one candidate, one rule,
one prefix) or keep only counts, so the Player has nothing to show between steps.

**ST-1. Inductive logic programming with traces.**

```ts
// omai-engine/logic/ilp
metagol(task, { maxEvents, inventedPrefix: 'inv' }): MilResult & {
  events: { kind: 'bound' | 'fact' | 'fail' | 'reuse' | 'new-clause' | 'bind' | 'invent' | 'reject' | 'accept' | 'none',
            goal?: string, note: string, program: string[], clauses: number }[]
  stopped: 'found' | 'none' | 'limit'
}   // or metagolAlgorithm with a per-resolution-step mode carrying that event
learnFromFailures(task: FailureTask & { predicates with optional types },
  { maxVars, maxBody, maxClauses, maxTests, constraints: { generalisation, specialisation, elimination } }): MilResult & {
  clauses: { text }[]; programs: { clauses: number[] }[]; testedAt: Int32Array; prunedAt: Int32Array
  prunedBy: (Constraint | null)[]; steps: { program, positives: boolean[], negatives: boolean[], constraints, pruned, remaining, solution }[]
  solution: number; enumerateTests: number }
foilProblem(background: string, positives: string): FoilTask & { constants, positives: [number, number][], negatives }
FoilState gains { t, currentText, coveredPositives, coveredNegatives, uncoveredPositives,
  candidates: { text, p, n, t, gain }[], event: { kind: 'start' | 'literal' | 'clause' | 'stuck' | 'done', chosen?, clause?: { text, removed, newlyCovered }, reason? } }
bottomClauseSearch(bottom, db, positive, negative, { score?: (p, n, length) => number /* default P - N - L + 1 */ }):
  { clause: { subset: number[], text, positives, negatives, score }, decision: 'refine' | 'consistent' | 'pruned' | 'leaf',
    best: { subset, text, score } | null, note }[]
lggTrace(a: Term, b: Term): { result, steps: { path, left, right, action: 'same' | 'descend' | 'new' | 'reuse', variable? }[], pairs }
lggClausesTrace(c, d); rlggTrace(e1, e2, background): { raw, ground, unlinked, linked, clause, steps }
thetaSubsumptionTrace(c, d): { targets: Term[], steps: { event: 'try' | 'match' | 'clash' | 'backtrack' | 'subsumes' | 'fails',
  literal, target, assignment, theta, note }[] }
conjunctionLattice(domains): { hypotheses, edges: [number, number][], level: number[] }     // bottom element included
topDownSearch(examples, domains) / bottomUpSearch(examples, domains):
  { hypothesis, positives, negatives, candidates: { hypothesis, p, n, score }[], note }[]
mineClosedRules(triples, { minSupport, minPcaConfidence, maxBody = 2 }): { text, head, body, support, headSize, bodySize,
  pcaBodySize, headCoverage, confidence, pcaConfidence, supporting, predictions }[]     // AMIE
predictLinks(rules): { subject, relation, object, score, rules }[]
propositionalise(db: { individuals: { id, attributes, label? }[], children: { name, rows: { id, parent, attributes }[] }[] },
  { method: 'attributes' | 'existential' | 'aggregate' | 'words', maxTests }): { name, values: number[], witnesses?: string[][] }[]
featureTable(db, features): number[][]
// omai-engine/logic/synthesis: FlashFill-style programming by example
stringVersionSpace(examples: { input, output }[]): { nodes, edges }; countByLength(space): number[]
topPrograms(space, k, ranking: 'fewest-atoms' | 'fewest-constants'); runStringProgram(atoms, input): string | null; atomText(atom)
```

Must reproduce aifn's event counts that the notes quote (Metagol: 29 events at one clause, accepted at event 68; 1,160,
12,616 and 314 events across the InventionCompare settings), the invented name `inv1`, and printed clauses with a space after each argument
comma. Unblocks **14** files (12 with nothing on omai): `generality-ordering-and-refinement/HasseSearch.tsx`, `predicate-invention/InventionCompare.tsx`, `meta-interpretive-learning/MetagolTrace.tsx`, `learning-from-failures/tasks.ts` and 10 more.

**ST-2. Rule learners with sub-step events.**

```ts
// omai-engine/rules
ripperAlgorithm(data, { ...RipperOptions, trace: 'phases' })   // one sub-step per state; state.event:
  //  { phase: 'grow', literals, split: Uint8Array /* 0 out, 1 grow, 2 prune */, grow: { p, n }, prune: { p, n } }
  //  { phase: 'prune', candidates: { literals, value /* (p - n) / (p + n) */ }[], kept }
  //  { phase: 'accept' | 'reject', literals, dl, minDl, reason? } | { phase: 'delete', literals, dl }
  //  { phase: 'optimise', original, replacement, revision, dls, chosen } | { phase: 'done', rules }
coveringAlgorithm(data, { ...CoveringOptions, trace: 'beam' })  // state.active: Uint8Array; state.event:
  //  { kind: 'grow', depth, beam: { literals, score }[], best: { literals, label, p, n, score }, covered }
  //  { kind: 'accept', rule } | { kind: 'remove', removed } | { kind: 'stop', reason, defaultLabel }
corelsAlgorithm(data, { ...CorelsOptions, order: 'breadth' | 'best', record: 'nodes' })  // state adds popped and
  //  nodes: { id, parent, prefix, bound, objective, generated, decided, status: 'queued' | 'expanded' | 'leaf' | 'bound'
  //           | 'lookahead' | 'support' | 'accurate-support' | 'permutation' | 'equivalent-points' }[]
c45RulesAlgorithm(data, tree, { cf }): Algorithm<{ rules, event: { kind: 'paths' } | { kind: 'generalise', index, dropped,
  before: { covered, errors, pessimistic }, after } | { kind: 'merge' } | { kind: 'select', label, kept, dropped, bits }
  | { kind: 'order', defaultLabel } }>;  c45RuleModel(state): RuleModel;  pessimisticError(n, e, cf)
booleanRuleColumnGenerationAlgorithm({ x /* 0/1 */, y }, { budget, maxDegree, compatible? }):
  Algorithm<{ clauses, weights, lpObjective, lambda, clause, reducedCost, added, lowerBound }>
booleanRuleSetModel(state): { selected, hammingLoss, errors, lpOptimal }
classAssociationRules(data, { minSupport, minConfidence, maxLength, nominal }):
  { literals, label, support, confidence, ruleCount, condCount, mask }[]
cbaAlgorithm(data, cars): Algorithm<{ rule, kept, covered, correct, defaultLabel, totalErrors, remaining }>
cbaModel(state): RuleModel;  cmar(data, cars, { coverage }): RuleModel       // weighted chi-squared prediction
ruleListPosterior(data, list, options): { logPrior, logLikelihood, logPosterior, counts: number[][], probabilities: number[][] }
mineAntecedents(..., { keepEquivalent: true })      // keep antecedents with the same cover as a shorter one
ruleQuality('rule-accuracy' | 'foil-gain' | 'precision' | ..., covered, target, prior); RULE_HEURISTICS (display names)
fitCovering(data, { thresholds: 'quantile', bins: 4 })    // quantile-edge literals (-Infinity < f <= edge)
// omai-engine/explain
ruleFitPath(data, rules, { linear, count, span, tolerance, maxSteps }): { alphas, coef: number[][], intercepts, nonzero, rules }
ruleFitPathPredict(path, t, x); ruleFitImportances(path, t)
// omai-engine/patterns
intervalSelectors(columns, { bins, ignore })   // equal-frequency [lo, hi) selectors, canonical refinement, cover bitsets
discoverSubgroups(selectors, target, { measure: 'klosgen', a /* [0, 1] */, search: 'exhaustive' })   // optimistic-estimate pruning for every a
```

Must reproduce the aifn vocabularies the notes count (26 two-condition Titanic antecedents, 36 at three; omai finds 25
and 33). Unblocks **11** files (7 with nothing on omai): `propositionalisation-and-relational-learning/RelationalFlattening.tsx`, `rules-from-decision-trees/TreeToRules.tsx`, `ripper/RipperPhases.tsx`, `sequential-covering/CoveringStepper.tsx` and 7 more.

**ST-3. A Bayesian optimisation loop with its posterior in every state.** One algorithm covers the six figures.

```ts
// omai-engine/tune
bayesianOptimisationAlgorithm(
  objective: (x: number[], key: Key) => number,
  box: { lo: number[], hi: number[] },
  { init, grid,
    acquisition: 'ei' | 'pi' | 'ucb' | 'thompson' | 'mes', xi, beta: number | 'srinivas', maxValues,
    noise: number | 'fit',
    surrogate?: 'gp' | { kind: 'random-forest', trees }, logCost?, interleaveRandom?,
    batch?: { size, strategy: 'kriging-believer' | 'constant-liar-min' | 'constant-liar-mean' | 'constant-liar-max'
                              | 'local-penalisation' | 'thompson' },
    constraints?: { threshold }[] }
): Algorithm<{ x, y, mean, sd, acquisition, next, nextIndex, best, bestX, hyper, evaluations, t,
               draw?, maxValues?, batchIndices?, batchAcquisition? /* [q, m] */, fantasies?,
               constraintMean?, constraintSd?, feasibility?, feasibleBest?, treePredictions? /* [B, m] */, random? }>
ucbBeta(t, { candidates, delta }): number          // Srinivas et al. schedule
multiFidelityBayesianOptimisationAlgorithm(objective: (x, fidelity, key) => number, box,
  { cost: number[], acquisition: 'mf-mes' | 'mf-gp-ucb' | 'ei-per-cost', kernels, refit, init, grid }):
  Algorithm<{ x, y, fidelity, mean /* [F, m] */, sd, acquisition, next, cost, best }>
```

Unblocks **8** files (1 with nothing on omai): `tuning-a-support-vector-machine-by-bayesian-optimisation/SvmBoWalkthrough.tsx`, `_shared/BoWalkthrough.tsx`, `batch-bayesian-optimisation/BatchStrategies.tsx`, `acquisition-functions/AcquisitionGallery.tsx` and 4 more.

**ST-4. Traces of inference and sequence algorithms.**

```ts
// omai-engine/sampling
hmcKernel(target, { stepSize, numIntegrationSteps, recordTrajectory: true })
  // info.trajectory: Float64Array[] (L + 1 positions), info.energies: number[], info.energyError
nealsFunnel(dim, { nonCentred: true, standardiseNeck: false })    // aifn's (v, z) form
// omai-engine/probprog/models (or message-passing)
clutterProblem({ weight /* 0.05..0.7 */, clutterVariance = 10, priorVariance = 100 })
  // sample(key, n, theta), logLikelihood, exactPosterior(x, { lower, upper, points }): { density, mean, variance, logEvidence }
clutterEpAlgorithm(problem, x, { damping })   // one site per step; state { site, posterior, cavity, tiltedMoments, logEvidence }
// omai-engine/nn
blellochScanAlgorithm(combine, x, identity); hillisSteeleScanAlgorithm(combine, x)
  // state { values, moves: { from, to }[], work, phase?: 'up-sweep' | 'clear' | 'down-sweep' | 'done', offset?, inclusive? }
flashAttentionAlgorithm(q, k, v, { queryBlock = 4, keyBlock = 4, causal?, scale? })
  // one tile per step, query blocks outer, causal skips removed;
  // state { max [Tq], normaliser [Tq], accumulator [Tq, dv], tile: { queries, keys } | null, tiles, skipped, t, output }
DecodeState gains last.probs, last.processed, last.kept: boolean[]       // or a recordDistributions option
beamSearchAlgorithm state gains tree: { id, parent, step, token, logprob, kept }[] and best
SpeculativeState gains round?: { drafted, acceptance, accepted, rejected, correction } and generatedCount
expectedTokensPerCall(alpha, gamma) = (1 - alpha^(gamma + 1)) / (1 - alpha)
// omai-engine/text
characterNgramLanguageModel(text, { order, smoothing: 'kneser-ney' }): LanguageModel   // with encode / decode
// omai-engine/datasets
nurseryRhymes(): string                                   // one character corpus
```

Unblocks **6** files (2 with nothing on omai): `expectation-propagation-clutter-problem/ClutterFigureExplorer.tsx`, `hamiltonian-monte-carlo/HmcTrajectories.tsx`, `parallel-scan/ScanStepper.tsx`, `decoding-strategies/DecodingStrategiesExplorer.tsx` and 2 more.

**ST-5. Linear-model steps and paths.**

```ts
// omai-engine/linear
linearSgdAlgorithm(data, { loss: 'squared', penalty: 'none' | 'l2' | 'l1' | 'elasticnet', alpha, l1Ratio,
  schedule: 'constant' | 'invscaling' | 'optimal', eta0, powerT, l1Handling: 'truncated' | 'subgradient',
  fitIntercept, shuffle }): Algorithm<{ weights, intercept, objective, zeros, epoch }>
  // sklearn SGDRegressor, one epoch per step, order permutation(foldIn(stepKey, ...)): same key -> coupled runs
subsetPath(data, { method: 'best' | 'forward' | 'backward', fitIntercept }):
  { sizes, subsets, rss, coef, intercept, all?: { sizes, rss } }     // every size, no stopping criterion
forwardStagewiseAlgorithm(design, { epsilon, fitIntercept })          // one epsilon step on the most correlated feature
forwardStagewisePath(data, { epsilon, maxSteps }): { coefs, l1, features, converged }
ridgeHypergradient(xTrain, yTrain, xVal, yVal, lambda): { loss, gradient }    // d loss / d ln lambda, implicit function theorem
ridgeHyperDescentAlgorithm({ xTrain, yTrain, xVal, yVal, eta }): Algorithm<{ t, lambda, loss, gradient }>
// omai-engine/numerics/inverse
landweberAlgorithm state gains omega and filterFactors        // 1 - (1 - omega d_j^2)^k
filterFactors(s, k, 'landweber' | 'tikhonov' | 'tsvd', omega?)
// linearModel params gain objective (the elastic-net objective of a fit)
```

Unblocks **6** files (1 with nothing on omai): `stability-of-stochastic-gradient-descent/CoupledSgdRuns.tsx`, `gradient-based-hyperparameter-optimisation/RidgeHyperDescent.tsx`, `best-subset-and-stepwise-selection/SubsetSearch.tsx`, `best-subset-and-stepwise-selection/StagewiseAgainstLasso.tsx` and 2 more.

**ST-6. TPE, BOHB, population-based training and fidelity schedules as runs.**

```ts
// omai-engine/tune
tpeAlgorithm(objective, space, { gamma, candidates, init }): Algorithm<{ observations, losses, good, threshold,
  marginals: { at, good, bad, ratio }[], candidates, scores, next, best, incumbent }>
bohbAlgorithm(surface, space, schedule: SynchronousSchedule, { rho, minPoints })
  : Algorithm<{ spent, incumbent: { final }, sampled, modelBudget, random: boolean[], points }>   // TPE per budget
simulateSchedule(curves: { budgets, values /* [n, B] */ } | ((config, budget, key) => number),
  schedule: FidelitySchedule, { asynchronous, workers }):
  Algorithm<{ evaluations: { config, rung, bracket, budget, loss, worker, start, end }[], promotions, incumbent, time, queue }>
populationBasedTrainingAlgorithm({ population, exploit: 'truncation' | 'none', explore: 'perturb' | 'resample' | 'none', readyInterval })
  : Algorithm<{ theta /* [P, 2] */, h, scores, best, events: { kind, member, source }[] }>
pbtToyProblem(): { score(theta: number[]): number, ... }     // Jaderberg et al.'s toy
```

omai's `successiveHalvingSchedule`, `ashaSchedule` and `nextAssignment` are the schedules; the simulator is missing.
Unblocks **6** files (5 with nothing on omai): `tree-structured-parzen-estimator/TpeWalkthrough.tsx`, `population-based-training/PbtToy.tsx`, `asynchronous-successive-halving/AshaTimeline.tsx`, `hyperband/HyperbandBrackets.tsx` and 2 more.

**ST-7. Logic programming steps.**

```ts
// omai-engine/logic
martelliMontanari(a, b, { maxSteps, occursCheck?: boolean })   // occursCheck false: 'check' becomes an 'eliminate' (Prolog =/2)
unificationAlgorithm(equations, { occursCheck?: boolean })
termToString(t, { spacing: 'standard' })                       // f(X, Y)
sldSteps(db, query, { maxDepth, maxSteps }): Algorithm<{
  event: { kind: 'start' | 'resolve' | 'builtin' | 'alternative' | 'success' | 'fail' | 'error' | 'exhausted',
           goal?, clause?, head?, unifier?, alternatives?, retry?, parent?, reason? },
  goals: Term[] | null, choices: number[], solutions: Answer[], node }>
sldTreeNodes(states, db): { id, parent, goal, goals, clause, unifier, created, closed,
  status: 'open' | 'expanded' | 'success' | 'failure' | 'pruned' | 'limit' | 'error', solution }[]
leastHerbrandModel(clauses, { maxRounds, maxFacts }): { facts: { term, round, clause, substitution, premises }[],
  rounds, fixpoint: boolean, error: string | null }      // definite programs with function symbols, round 1 = the facts
herbrandBase(clauses): { constants, predicates, size }
// parse errors carry { line, column }
```

Must reproduce `f(X, g(X)) = f(Y, Y)` unifying with Y bound to g(Y) when the check is off, and
`nat(0). nat(s(X)) :- nat(X).` stopping at the bound with `fixpoint: false`. Unblocks **3** files (3 with nothing on omai): `unification-and-resolution/UnificationStepper.tsx`, `unification-and-resolution/SldTreeStepper.tsx`, `horn-clauses-and-logic-programs/LeastModelGrowth.tsx`.

**ST-8. AdaBoost staged decisions.** `ensembles.adaBoostClassifier` fitted values gain
`stagedDecisionFunction(x): Float64Array[]` (the normalised SAMME vote after each round, as `gradientBoostingClassifier`
has) and `stagedPredict(x)`. The revive route reproduces aifn's margins and errors but costs 3.5x (P-6). Unblocks **2** files (2 with nothing on omai): `margin-theory-of-boosting/BoostingMargins.tsx`, `weak-and-strong-learnability/WeakToStrong.tsx`.

**ST-9. CMA-ES population.** `CmaesState` gains `population: Float64Array` (λ x n row-major, the offspring sampled in the
generation that produced the state) and `populationValues: Float64Array`, so
`iterate(cmaesAlgorithm(f, x0, { sigma0, popSize: 12 }), { maxSteps: 120, key })` drives the Player. Unblocks **1** file: `evolution-strategies-and-covariance-matrix-adaptation/CmaEsExplorer.tsx`.

### Neural-network functions and cost models (44 files)

**NF-1. Spec-based cost models (pure arithmetic, safe on a drag).** `nn.flops`, `layerTable` and `parameterCount` need a
built module with allocated weights (VGG-16 alone allocates 138 M), count FLOPs (2 per multiply-add plus elementwise ops)
rather than multiply-accumulates, and give no receptive field. The figures need costs from a description.

```ts
// omai-engine/nn (one cost module)
convolutionCost(spec: { kind?: 'conv' | 'grouped' | 'depthwise' | 'transposed', inChannels, outChannels?, kernel,
  stride?, padding?: number | number[] | 'same', dilation?, groups?, outputPadding?, bias?, input: number[] }):
  { params, weights, biases, multiplies, outputShape, outChannels, groups }
type LayerSpec = conv | depthwise | transposed | pool | globalPool | dense | norm | channelScale | activation
               | sequence | add | concat | gate          // aifn's tree
layerCost(spec: LayerSpec, input: [C, ...spatial]): { params, multiplies, outputShape, depth,
  receptiveField: { size: number[], jump: number[] } }
networkCost(layers: LayerSpec[], input): ReturnType<typeof layerCost> & { layers: { label, inputShape, ...cost }[] }
convolutionStackCost({ channels, shape }, layers)
convolutionAlgorithmCosts({ height, width, inChannels, outChannels, kernel, batch?, tile?, precomputedKernels? }):
  { direct, im2col, fft, winograd }      // multiplies, transforms, workspace per algorithm
winogradTransforms(m, r, points?): { AT, G, BT }; winogradTile(d, g, t, { precision: 'float32' | 'float64' })
winogradRelativeError(key, m, r, trials): { winograd, direct }      // omai-engine/numerics/convolution
attentionCost(method: 'full' | 'flash' | 'window' | 'block' | 'linear' | 'linformer' | 'lsh', n,
  { headWidth?, window?, blockSize?, topK?, features?, rank?, buckets?, rounds? }): { multiplyAdds, scoreMemory }
layerLinearCost(n, dModel, ffnRatio = 4): number                     // (4 + 2 rho) n d^2
kvCacheMemory({ layers, heads, headDim, kvHeads?, latentDim?, ropeDim?, bytesPerValue?, window? }, length, batch = 1):
  { valuesPerToken, bytesPerToken, tokens, bytes, relativeToMultiHead }   // 2 l g d_h per token; l (d_c + d_R) for latent attention
servingMemory(model: { parameters, layers, kvHeads, headDim }, setup: { weightBits, kvBits, batch, context }, device?):
  { weights, kvCache, total, fits }
decodeThroughput(model, setup, device: { memoryGb, bandwidthGbs, tflops }):
  { memoryTime, computeTime, stepTime, tokensPerSecond, bound: 'memory' | 'compute', intensity, ridgeBatch }
LLAMA_3_1_8B, LLAMA_3_1_70B: { layers, hidden, intermediate, heads, kvHeads, vocab, parameters }
adapterParameters(shape, rank, targets: ('q' | 'k' | 'v' | 'o' | 'gate' | 'up' | 'down')[]): number
fineTuningMemory(shape, { method: 'full' | 'lora' | 'qlora', rank, targets, microBatch, sequence, checkpointing,
  logits: 'chunked' | 'full', optimiser: 'adam32' | 'adam8' | 'paged', doubleQuant, attention: 'fused' | 'stored' },
  { memoryGb }): { weights, adapterState, optimiserState, gradients, activations, logits, total, fits }   // bytes
fineTuningCompute(shape, setup, { tokens, epochs, mfu, peakFlops, pricePerHour }): { flopsPerToken, seconds, cost }
```

Must reproduce aifn's multiply-accumulate counts and receptive fields exactly (the readouts quote them). Unblocks **19** files (17 with nothing on omai): `depthwise-and-grouped-convolution/GroupedConvolution.tsx`, `fast-convolution-algorithms/AlgorithmCosts.tsx`, `one-by-one-convolution/BottleneckCost.tsx`, `video-and-three-dimensional-convolution/VideoConvolutionCost.tsx` and 15 more.

**NF-2. Layers and functions for convolutional, graph and quantised networks.**

```ts
// omai-engine/nn
pairNorm(h, { scale }): Value                           // PairNorm-SI
dropEdge(key, g: Graph, p): Graph
propagationStack(g, x, { depth, variant: 'plain' | 'residual' | 'initial-residual' | 'pairnorm' | 'dropedge',
  alpha?, scale?, dropProbability?, key? }): number[][][]       // weight-free stacks, every depth kept
deformableConv2d(input, offsets, weight, { mask?, stride?, padding?, dilation? }): Value   // torchvision deform_conv2d
deformableConvolutionAt(image, kernel, centre: [r, c], offsets: [dr, dc][], { dilation?, mask? }):
  { value, taps: { index, regular, position, sample: { value, taps: { row, col, weight }[] }, weight, mask }[],
    offsetGradient: [number, number][] }
bilinearSample(image, [r, c], { cval: 0 }): { value, taps: { row, col, weight }[], gradient: [number, number] }   // signal/image
squash(s, { axis }); capsulePredictions(weights /* [I, J, Dout, Din] */, poses /* [I, Din] */): Value
dynamicRouting(predictions /* [I, J, D] */, iterations, { priors? })   // per iteration { couplings, inputs, outputs, agreements, logits }
dilatedTapCoverage(n, kernel, dilation): number[]   // share of n x n positions where exactly c of k^2 taps land inside
meanValidTaps(n, kernel, dilation): number
diffPool(adjacency, z, assignmentLogits, { linkNorm?: 'squared-mean' | 'frobenius' }):
  { s, x, adjacency, linkLoss /* ||A - S S^T||_F^2 / n^2 */, entropy }     // differentiable
attentionPool(x, scores, batch, numGraphs): { pooled, weights }
gatConv(..., { variant: 'gat' | 'v2' })    // GATv2: alpha_ij = softmax_j a^T LeakyReLU(W_src x_j + W_dst x_i)
t5RelativeBucket(relative, { buckets = 32, maxDistance = 128, bidirectional = true }): Tensor   // int32, HF _relative_position_bucket
t5RelativeBias(table /* [buckets, heads] */, length, sourceLength?, options): Value /* [heads, L, S] */
quantise(x, qp, { rounding?: 'nearest' | 'stochastic', key? })            // stochastic: floor(x / s + u), u ~ U[0, 1)
quantisationError(x, xq, { qp? })   // adds clipped: share of x outside [(qmin - z) s, (qmax - z) s]
hopfieldCapacity(key, { units, maxPatterns, trials, flip, beta }): { patterns, classical, modern }   // nn/blocks
```

Unblocks **12** files (3 with nothing on omai): `deformable-convolution/DeformableSampling.tsx`, `capsule-network/RoutingByAgreement.tsx`, `segmentation-decoders/AsppSampling.tsx`, `modern-hopfield-network/HopfieldComparisonExplorer.tsx` and 8 more.

**NF-3. Recurrent and state-space pieces.**

```ts
// omai-engine/nn
deltaRule(q, k, v, beta, s0?, { decay?: TensorLike /* alpha_t, [..., L] or number */, states?: boolean })
  : { output, state, states?: Value /* [..., L, dv, dk] */ }                 // Gated DeltaNet
rgLru(x /* [T, D] or [B, T, D] */, { wa, ba, wx, bx, lambda }, { c = 8, h0? })
  : { output, decay, recurrenceGate, inputGate, inputScale }               // Griffin 2.4, log-space decay
rgLruLambda(decayAtC, c = 8): Value
mlstm(q /* [T, d] */, k, v, iPre /* [T] */, fPre, { forget: 'sigmoid' | 'exp', form: 'recurrent' | 'parallel' })
  : { output, stabiliser /* m_t */, normaliser? }                          // Beck et al. 2024
semiseparableMask(a): Value /* [T, T] */      // exp of the masked segment sum of log a, exact zeros for a zero decay
ssdCost(T, N, P, Q): { intraChunk, stateProducts, sequentialSteps }
implicitFilter(key, length, { features, width, depth, frequency, decay, bias }): { filter, raw, window }
  // Hyena: FFN with sin(omega .) on the K-exponential positional encoding, times exp(-alpha t / L) + bias
convolutionMultiplies(L): { direct, fft, padded }
hippoOnline(u, dt, { measure: 'legs' | 'legt', order, theta?, method?: 'bilinear' }): Value /* [T, N] */   // nn/blocks
hippoWindow(measure, t, theta): [a, b];  hippoReconstruct(state, measure, t, theta, xs): Value
parityRecurrence(bits, lambda, { precision }): number[]              // state rounded toward zero to b binary digits
parityAccuracyByLength({ lambda, precision, maxLength, readout: 'threshold' | 'any' }): { accuracy, values }
onesUntilZero(lambda, precision, maxCount?): number
associativeRecallProbe(key, { pairs, dims, trials, valueVocab, scale, beta }): { dims, attention, linear, delta }   // MQAR
scanOrder(kind: 'row' | 'column' | 'snake' | 'hilbert', rows, cols): number[]
routePositions(routes: { order, reverse? }[], rows, cols): number[][]
sequenceDistance(positions, a, b): number; visibleTo(positions, cell, other): boolean; neighbourPairs(rows, cols)
```

Unblocks **9** files (3 with nothing on omai): `delta-rule-and-test-time-training/AssociativeRecall.tsx`, `gated-linear-recurrence/GatedDecayExplorer.tsx`, `expressiveness-of-linear-recurrences/ParityTracking.tsx`, `long-range-and-recall-benchmarks/RecallByStateSize.tsx` and 5 more.

**NF-4. Attention variants and masks.**

```ts
// omai-engine/nn
sparseAttentionMask(n, pattern: 'full' | 'sliding' | 'dilated' | 'strided' | 'global' | 'bigbird',
  { window?, dilation?, stride?, globals?, random?, causal?, key? }): Value   // bool [n, n], diagonal set; BigBird keys from key
attentionReach(mask, layers): Value                                          // boolean powers of mask OR I
maskDensity(mask): { pairs, keysPerQuery }
blockScores(q, k, blockSize, { causal?, scale?, normalise? }): Value /* [n, ceil(n / B)] */
selectBlocks(scores, blockSize, { topK?, current?, first?, causal? }): number[][]
blockSparseMask(n, blockSize, selected, causal?): Value;  capturedWeight(weights, mask): Value /* [n] */
topicTokens(key, n, d, topics, spread): { q, k, topic }
linformerAttention(q, k, beta, projection /* [k, n] */); nystromAttention(q, k, beta, landmarks, { rtol })
angularLshBuckets(xs, rotations): number[][]; lshAttention(q, k, beta, rotations): { weights, keysPerQuery }
segmentMeans(n, k): Value;  rowTotalVariation(approx, exact): number          // metrics
linearAttentionWeights(q, k, { causal?, featureMap?, eps? }): Value /* [L, S], phi(q) phi(k)^T row-normalised */
linearAttention(q, k, v, { causal, featureMap, returnStates: true }): { output, states /* [L, m, dv] */, normalisers }
positiveRandomFeatures(key, d, m, { orthogonal? }): { weights, featureMap(x) }  // FAVOR+, exp(w^T x - |x|^2 / 2) / sqrt(m)
```

Unblocks **5** files (2 with nothing on omai): `_shared/AttentionPatterns.tsx`, `trainable-sparse-attention/BlockSelection.tsx`, `low-rank-and-hashing-attention/LowRankHashing.tsx`, `sliding-window-and-sparse-attention/MaskGrid.tsx` and 1 more.

### Trainers for small models (41 files)

omai has the modules, losses and optimisers. The site may not write training loops in widgets, so each figure needs a
trainer that returns what it draws. Common shape: a `Method` on the trainer base, run by `session(method, { steps, key })`,
logging its series under a declared contract and keeping checkpoints every `every` steps (with `shown` and `samples`
options where the figure draws them).

**TR-1. Classifiers, encoders and probes.**

```ts
// omai-engine/learn
mlpClassifier({ hidden: number[], activation: 'tanh' | 'relu', optimiser: { kind: 'adamw', learningRate, weightDecay },
  steps, batchSize: number | 'all', standardise }).fit(data, { key })     // predictProba; 250 full-batch AdamW steps default here
// omai-engine/nn (or embedding)
contrastiveDualEncoder({ inA, inB, hidden, dim, temperature: 'learned' | number, batchSize, stepSize })
  // checkpoints { params, temperature, zeroShot, retrievalTop1 }; embed(params, x, 'a' | 'b')
grokkingRun({ p, width, embed, learningRate, weightDecay, recordEvery, checkpointEvery })   // ModularMlp + adamw
lowRankFit(target, { rank, scale: 'inverse' | 'inverse-sqrt', alpha, optimiser: 'sgd' | 'adam', learningRate, steps,
  init: 'lora' | 'pissa', every, key }): { losses, floor /* Eckart-Young */, scale, targetSpectrum, checkpoints: { step, spectrum }[] }
graphAutoencoder({ hidden: [16, 8], negatives: 'resample' })   // over { edgeIndex, x }; logs loss and test AUC
// omai-engine/explain
featureVisualisation options { l2?, clip?: [lo, hi], normalise?: boolean, init?: { mean, sd }, parametrisation: 'pixel' }
  // normalised gradient ascent on raw pixels, jitter, blur every 4 steps, no sigmoid
classActivationMap(features /* [C, h, w] */, classWeights /* [C] */): number[][]
gradCam(..., { weighting?: 'grad-cam' | 'grad-cam++', layer: path })
```

The CNN chapter (`_shared/small-cnn.ts` and its three figures) can move to `nn.Sequential` trained by `optim.adam` once the
explain options and DS-4's `shapeTexture` exist. Unblocks **11** files (4 with nothing on omai): `paired-data-curation/ScoreFiltering.tsx`, `_shared/ClassifierDashboard.tsx`, `clip/ClipExplorer.tsx`, `_shared/small-cnn.ts` and 7 more.

**TR-2. Generative models.**

```ts
// omai-engine/nn (or a generative domain)
ganAlgorithm({ x }, { game: 'non-saturating' | 'minimax' | 'wasserstein' | 'hinge', criticSteps, hidden,
  critic: Optimiser, generator: Optimiser, gradientPenalty?, samples, grid, checkpoints })
  // checkpoints { samples, field on the grid, coverage: { hit, modes } }; series generatorLoss, criticLoss
semiSupervisedGanAlgorithm({ labelledX, labelledY, unlabelledX, classes }, { hidden: [32, 32], activation: 'leaky-relu',
  fakes: { kind: 'feature-matching' | 'non-saturating' | 'none' } | { kind: 'fixed', sampler }, criticOptimiser, generatorOptimiser })
  // K + 1 discriminator with a fixed 'generated' logit; classAndFakeProbabilities(params, x), generatedPoints(params, z),
  // complementSampler(x, box, radius)
semiSupervisedVaeAlgorithm({ labelledX, labelledY, unlabelledX, classes }, { latent: 1, hidden, mode: 'm2' | 'classifier',
  classWeight, optimiser })   // M2; m2ClassProbabilities(params, x), m2Decode(params, z, y)
realNvpAlgorithm({ x }, { layers, hidden, optimiser, batchSize, grid, samples, checkpoints })
  // checkpoints { density on the grid, samples, layers: the data after each coupling }; series nll
jemAlgorithm({ x, y }, { test, ood, hidden, mode: 'jem' | 'ce', sgld: { steps, stepSize, noise, buffer, reinit }, optimiser, grid, checkpoints })
  // checkpoints { logits on the grid, samples, accuracy, ece, oodAuroc }; series crossEntropy, dataEnergy
dbnAlgorithm(data, { layers, epochs, learningRate, k, labelsPerClass, fineTuneEpochs, sampleSteps, samples })
  // per checkpoint { layer, epoch, weights, samples }; reconstructionError per layer; fineTune { pretrained, random, labelled, test }
mixtureDensityNetwork({ components, hidden, steps, every, seed })
  // checkpoints { step, mixture params, mean-model params }, history { nll, meanMse }; predict(x) -> dists Mixture per row
```

Unblocks **8** files (7 with nothing on omai): `semi-supervised-generative-adversarial-networks/SganExplorer.tsx`, `semi-supervised-variational-autoencoders/M2Explorer.tsx`, `_shared/figure-helpers.tsx`, `deep-belief-network/DbnExplorer.tsx` and 4 more.

**TR-3. Physics-informed networks.**

```ts
// omai-engine/dynamics/pde (or a new omai-engine/pinn)
pinnTraining(problem: FieldProblem, {
  hidden, activation, collocation, initialPoints, boundaryPoints,
  weights: Partial<Record<'residual' | 'initial' | 'boundary' | 'data', number>>,
  constraint: 'soft' | 'hard', balancing: 'fixed' | 'gradient-norm', balanceEvery, balanceAlpha, maxWeight,
  sampling: 'fixed' | 'residual-adaptive', resampleEvery, resampleK, resampleC,
  fourier: { count, scale } | null, causal: { epsilon, bins } | null, curriculum: { name, from, steps } | null,
  trainable: Record<string, number>, drop: LossTerm[], data: { x, t?, y } | null,
  adamSteps, learningRate, lbfgsSteps, grid: [nx, nt], every, measureGradients, key })
  // a Method with contract pinn/loss, pinn/term/*, pinn/weight/*, pinn/coefficient/*, pinn/error; snapshots
  // { phase, done, terms, loss, termLoss, weights, coefficients, gradientNorms, errorSteps, error2, conditionError,
  //   xs, ts, prediction, residual, solution, collocation, causalWeights }
heatProblem(kappa, distanceScale?); burgersProblem(nu) /* Cole-Hopf solution */; poissonProblem(k)
layerProblem(epsilon); convectionProblem(beta)
  // each { residual(d: { u, ut, ux, uxx }, coefficients), domain, initial, boundary, solution?, lift?, distance?, coefficients }
```

Includes scrambled Sobol collocation. omai's `partialDerivative`, `pdeResidualLoss`, `boundaryLoss`,
`initialConditionLoss`, `gradientNormWeights`, `adam` and `lbfgsAlgorithm` are the pieces. Unblocks **7** files (6 with nothing on omai): `hard-constraints-for-physics-informed-networks/SoftAndHardConditions.tsx`, `inverse-problems-with-physics-informed-networks/RecoverDiffusivity.tsx`, `physics-informed-network-for-the-heat-equation/HeatPinn.tsx`, `physics-informed-network-for-burgers-equation/BurgersPinn.tsx` and 3 more.

**TR-4. Consistency-regularisation trainer (semi-supervised).**

```ts
// omai-engine/learn (or nn)
consistencyTraining(problem: { labelledX, labelledY, unlabelledX, classes }, {
  model, method: { kind: 'pi-model' | 'temporal-ensembling' | 'mean-teacher' | 'vat' | 'uda' | 'fixmatch' | 'mixmatch', ... },
  weight, rampUp, steps, weak, strong, batch, optimiser,
  threshold?: number | { kind: 'adaptive', ... }, annealing? }): Algorithm<{ params, teacher?, pseudo, mask, maskRate,
  pseudoAccuracy, targets, thresholds, diverged }>
predictProbabilities(model, params, x); sharpen(p, T, { axis })      // nn/functional
```

Must reproduce the seeded outcomes the captions state (FixMatch 86.5% / 94.8% / 84.4%; the fixed threshold leaving class
A unlabelled) on the same data. Unblocks **5** files (3 with nothing on omai): `fixmatch/FixMatchViews.tsx`, `_shared/consistency-runs.ts`, `consistency-regularisation/ConsistencyBoundary.tsx`, `unsupervised-data-augmentation/StrongAugmentationConsistency.tsx` and 1 more.

**TR-5. Autoencoder runs.**

```ts
// omai-engine/nn (trainer base)
autoencoderRun(data, { kind: 'autoencoder' | 'vae' | 'cvae' | 'vqvae' | 'rqvae', latent, hidden, beta, observationSd,
  codes?, depth?, steps, stepSize, batchSize, checkpoints, shown, samples }, { key })
  // checkpoints { step, codes, reconstructions, samples, sampleLabels, codebook?, stageCodes?, partialReconstructions? }
  // history { step, reconstruction, regulariser }; cvae conditions encoder and decoder on the one-hot label
```

omai's `losses.vectorQuantise` and EMA codebook update are the pieces. Unblocks **4** files (3 with nothing on omai): `vector-quantised-variational-autoencoder/VqVaeTraining.tsx`, `residual-quantised-variational-autoencoder/RqVaeTraining.tsx`, `variational-autoencoder/VaeExplorer.tsx`, `conditional-variational-autoencoder/CvaeExplorer.tsx`.

**TR-6. Post-training and recommender runs.**

```ts
// omai-engine/nn (or a post-training domain)
toyPolicyTraining({ features: number[][], theta0: number[] },
  { method: 'sft', targets } | { method: 'dpo', pairs, beta, loss: 'dpo' | 'ipo' | 'simpo', gamma?, nllWeight? }
  | { method: 'grpo', rewards, groupSize, beta?, clip?, advantage?, dynamicSampling? },
  { optimiser, steps, key }): Algorithm<{ theta, probs, loss, logpChosen?, logpRejected?, margin?, accuracy?, kl, entropy }>
  // pi_theta(k) proportional to exp(theta^T phi_k), frozen reference theta0
// omai-engine/rl
grpoAlgorithm(problem: { prompts, actions, logits(theta, x), reward(x, a) }, theta0, { groupSize, learningRate, optimiser,
  beta, clip: number | { low, high }, advantage: { baseline, scale }, dynamicSampling, updatesPerBatch })
  : Algorithm<{ theta, probs, meanReward, fracZeroStd, entropy, kl, clipFraction, loss }>
  // GRPO, Dr. GRPO and RLOO baselines and scales; DAPO decoupled clip; Schulman's k3 KL
// omai-engine/learn (or pgm)
bradleyTerryReward({ features?, l2 }).fit({ chosen, rejected })    // logistic regression without intercept on differences; score(x)
// omai-engine/learn (or a retrieval domain)
recommenderRun({ data, model: 'bpr' | 'two-tower' | 'neural-collaborative-filtering' | 'item-knn' | 'popularity',
  dimension, epochs, stepSize, key })   // checkpoints { epoch, userMap, itemMap /* joint 2-D PCA */, recall@10, ndcg@10 }
```

Unblocks **4** files (1 with nothing on omai): `direct-preference-optimisation/LikelihoodDisplacement.tsx`, `reinforcement-learning-with-verifiable-rewards/SharpeningCoverage.tsx`, `reward-models/Overoptimisation.tsx`, `recommender-systems/RecommendersExplorer.tsx`.

**TR-7. Continuous-depth models.**

```ts
// omai-engine/nn (trainer base)
neuralOdeClassifier({
  kind: 'node' | 'anode' | 'resnet',
  hidden,
  augment,
  solver: { method: 'RK4' | 'Euler', dt },
  frames,
})
// logs training/loss; checkpoints { paths [frames, P, S], evaluations }, times and shown indices
svfm({
  components,
  selection: 'pick-and-stick' | 'forward-filter',
  losses: { transport, variance },
  hidden,
  learningRate,
  checkpoints,
})
// checkpoints { paths [frames, P, S], weights [frames, P, K] }, frameTimes, gridTimes
```

omai's `ODEBlock`, `AugmentedODEBlock` and `SDEBlock` are the modules. Unblocks **2** files (2 with nothing on omai): `stochastic-vector-field-mixtures/SvfmExplorer.tsx`, `neural-ordinary-differential-equations/NeuralOdeExplorer.tsx`.

### Semi-supervised learning (24 files)

**SS-1. Self-training with per-round state.** omai's `learn.selfTrainingAlgorithm` is scikit-learn's
`SelfTrainingClassifier`: labels kept for good, no per-class cap, no student, state of labels, iteration and params.

```ts
// omai-engine/learn
selfTrainingAlgorithm(data, { base, student?, augment?: (data: LearnData, key: Key) => LearnData,
  criterion: 'threshold' | 'k_best' | 'k_best_per_class', threshold, kBest?, perClass?,
  keep: 'recompute' | 'accumulate', maxIter, evaluate?: TensorLike,
  diagnostics?: { truth, evaluateTruth } })
  // state { round, probs: Float64Array, fitted: Int32Array, proposed: Int32Array, proposedCount, proposedPerClass,
  //         evaluateProbs?, pseudoLabelError?, unlabelledAccuracy?, evaluateAccuracy?, converged }
```

Unblocks **7** files (3 with nothing on omai): `semi-supervised-assumptions/AssumptionMethods.tsx`, `_shared/models.ts`, `pseudo-labelling/ThresholdSweep.tsx`, `noisy-student/NoisyStudentGenerations.tsx` and 3 more.

**SS-2. A logistic classifier with `predictProba`.** `linearModel({ family: 'binomial' })` predicts the probability but
offers no `predictProba` [n, 2], so it cannot be the base of `selfTraining` or a `roc_auc` scorer. Wanted: `predictProba`
on the binomial family (or `learn.logisticRegression({ alpha, fitIntercept })` as a classifier), so that
`pipeline(randomFourierFeatures({ nComponents, lengthScale, key }), logisticRegression({ alpha: l2 / n }))` replaces the
site's aifn `randomFeatureLogistic`. Also wanted by `detecting-leakage/ShuffledLabelControl.tsx` and
`stratified-cross-validation/StratifiedRareClass.tsx`, which use thin wrappers. Unblocks **5** files (2 with nothing on omai): `semi-supervised-assumptions/AssumptionMethods.tsx`, `_shared/models.ts`, `self-supervised-pretraining-for-semi-supervised-learning/pretraining-study.ts`.

**SS-3. Exact graph label propagation.** omai's `labelPropagation` and `labelSpreading` are scikit-learn's iterative forms
on a full RBF or 0/1 k-NN graph.

```ts
// omai-engine/graph (or learn)
pointAffinity(x, { gamma, neighbours? }): Tensor    // exp(-gamma |xi - xj|^2), zero diagonal, optional symmetrised k-NN
harmonicLabels(w: Graph | TensorLike, labels, { classes }): { scores, labels }
  // F_U = (D_UU - W_UU)^-1 W_UL Y_L; unreachable nodes stay at zero with label -1
labelSpreading(w, labels, { alpha, classes })        // exact limit (1 - alpha)(I - alpha S)^-1 Y, row-normalised
harmonicExtension(x, scores, queries, { gamma, neighbours? })   // Nadaraya-Watson out-of-sample rule (Delalleau et al. 2005)
neighbourhoodGraph(x, rule: { kind: 'full' } | { kind: 'knn' | 'mutual-knn', k } | { kind: 'epsilon', epsilon }
  | { kind: 'b-matching', b }, weighting: { kind: 'binary' } | { kind: 'heat', sigma })
  : { affinity, edges: { from, to, distance, weight }[], counts: number[], graph }
```

Unblocks **5** files (1 with nothing on omai): `label-spreading/NoisyLabels.tsx`, `graph-construction-for-semi-supervised-learning/GraphBuilder.tsx`, `transductive-and-inductive-learning/RefitOrExtend.tsx`, `semi-supervised-assumptions/AssumptionMethods.tsx` and 1 more.

**SS-4. Low-density separation methods.**

```ts
// omai-engine/learn
gradientTsvmAlgorithm({ labelled, labels, unlabelled }, { C, Cstar, doublings, sharpness = 3, balance?: number | null, solver })
  : Algorithm<{ stage, Cstar, weights, bias, objective, labelledLoss, unlabelledLoss, unlabelledOutputs }>
  // Chapelle and Zien: squared hinge on labels, exp(-3 f^2) on unlabelled outputs, balance constraint, L-BFGS,
  // continuation over C* 2^(k - 10); plus gradientTsvmFit(problem, { C, Cstar, balance }).decision(rows)
entropyMinimisation({ lambda, l2, solver: { kind: 'lbfgs', maxIter } })     // estimator on (x, y with -1 unlabelled)
entropyMinimisationPath(data, { lambdas, l2, maxSteps }): { params, lambda, objective, crossEntropy, entropy, converged }[]
clusterThenLabel(responsibilities, labels, { classes }): { clusterClass: Int32Array, proba(responsibilities) }
thresholdErm(sample, domain); lowDensityThreshold(sample, density: { x, f }, domain)
// omai-engine/losses
symmetricHinge(t): Value /* max(0, 1 - |t|) */; symmetricSigmoid(t, { sharpness = 3 }) /* exp(-s t^2) */; symmetricRamp(t)
```

Unblocks **5** files (1 with nothing on omai): `semi-supervised-assumptions/AssumptionMethods.tsx`, `when-unlabelled-data-helps/ThresholdCurves.tsx`, `low-density-separation/UnlabelledLosses.tsx`, `transductive-support-vector-machine/TransductiveMargin.tsx` and 1 more.

**SS-5. Semi-supervised Gaussian EM and novelty scores.**

```ts
// omai-engine/mixture
semiSupervisedGaussianEmAlgorithm({ x, labels /* -1 unlabelled */, classes },
  { covarianceType: 'diag' | 'full' | 'tied', start: 'per-class' /* labelled-only fit */, unlabelledWeight,
    varianceFloor, regularisation, objective: 'per-row', tol })
  : Algorithm<{ t, weights, means, covariances, responsibilities, objective, converged }>
classPosterior(state, x): Float64Array
// omai-engine/anomaly (or learn)
gaussianNoveltyScores(x, labels, classes): { score /* min_k squared Mahalanobis, pooled covariance */, pValue /* chi2 sf, d dof */ }
```

Unblocks **4** files (1 with nothing on omai): `generative-semi-supervised-learning/SemiSupervisedEm.tsx`, `_shared/figure-helpers.tsx`, `when-semi-supervised-learning-fails/MisspecifiedEm.tsx`, `open-set-semi-supervised-learning/open-set-study.ts`.

**SS-6. Co-training and tri-training state.**

```ts
// omai-engine/learn
coTrainingAlgorithm(data, { base, viewA, viewB, perRound: number[] /* per class */, pool, threshold?, tie: 'first' | 'confident',
  evaluate?, test? })   // state { source: Int8Array /* who labelled each point */, labelledAt, inPool, probs: [Float64Array, Float64Array],
                        //         added, addedWrong, evaluateProbs?, testAccuracy?: [a, b, product] }
productOfExperts(p, q)
triTrainingAlgorithm(data, { base, maxRounds, redrawMissingClass: true, evaluate?, diagnostics?: { truth } })
  // state { decisions: Int32Array[3], evaluateDecisions, pseudo: Int32Array[3], updated: boolean[3], errorBound, lastSize,
  //         unlabelledAccuracy?, pseudoLabelError?, converged }
```

Unblocks **2** files (2 with nothing on omai): `co-training/CoTrainingViews.tsx`, `tri-training-and-disagreement-methods/TriTrainingVotes.tsx`.

**SS-7. Constrained clustering and density-sensitive distances.**

```ts
// omai-engine/cluster
constrainedKMeansAlgorithm(x, init, { rule: 'cop' | 'pck', weight, mustLink, cannotLink, onInfeasible: 'fail' | 'relax' })
  : Algorithm<{ t, centres, labels /* -1 unplaced */, failed, converged }>
constraintClosure(n, mustLink, cannotLink): { members, component: Int32Array, consistent }
// omai-engine/learn (metric learning)
relevantComponentAnalysis(x, chunklets: number[][]): { whitening, transform(x) }
// omai-engine/distances (or learn)
rhoPathDistances(points, sources, { rho, neighbours?, graph? }): { distances, costs, predecessors, graph }
  // Dijkstra with edge cost e^(rho d) - 1, D = ln(1 + cost) / rho
rhoPathExtend(points, queries, result, near?); rhoQueryNeighbours(points, queries, k?); rhoPathNodes(result, source, target)
```

Unblocks **2** files (1 with nothing on omai): `low-density-separation/DensityPathDistance.tsx`, `semi-supervised-clustering/ConstrainedClustering.tsx`.

### Statistics, smoothing and probabilistic programming (21 files)

**SP-1. Closed forms and small studies.**

```ts
// omai-engine/stats
jamesSteinRisk(key, { p, norms, repeats, target: 'zero' | 'grand-mean', sigma2 }): { norms, mle, jamesStein, positivePart, exact }
jamesSteinExactRisk(p, distance, { target, sigma2 })   // sigma^2 (p - (p - 2)^2 E[1 / chi2_p(lambda)]); or dists.noncentralChi2(df, nc).inverseMean()
expectedNormalMaximum(J: number): number               // mean of the law with cdf Phi^J, J >= 1 real
bestOfNWeights(M, n); bestOfNCurve({ proxy, gold, ns }): { n, kl, proxy, gold }[]; bestOfNKl(n) = log n - (n - 1) / n
trackingMetrics(estimate, truth, sd, { change, burnIn }): { lag, overshoot, noise, rmseBefore, rmseAfter, coverage }
// omai-engine/information
gaussianMutualInformation(rho, { dims }); correlationForMutualInformation(mi, { dims })   // rho = sqrt(1 - e^(-2 I / d))
// omai-engine/metrics
passAtK(n, c, k)      // unbiased estimator;  passAtKExact(p, k) = 1 - (1 - p)^k
// omai-engine/numerics/linalg
johnsonLindenstraussEps(n, k): number   // smallest eps with 4 ln n / (eps^2 / 2 - eps^3 / 3) <= k; NaN when k < 24 ln n
```

Unblocks **7** files (1 with nothing on omai): `james-stein-estimator/SteinRisk.tsx`, `overfitting-in-model-selection/BestOfJScores.tsx`, `skill-rating/SkillTrackingExplorer.tsx`, `mutual-information-maximisation/MiBounds.tsx` and 3 more.

**SP-2. P-splines on a fixed range.** omai's `ps` basis spans the data's range; the figures fix [−1, 1] and need
leverages, edf and the GCV path.

```ts
// omai-engine/stats/smoothing
pspline(x, y, { lambda: number | 'gcv', segments, degree = 3, order = 2, range?: [a, b] })
  : { evaluate(x): Tensor, fitted: Tensor, leverage: Tensor, edf: number, gcv: number, coef: Tensor }
psplineGcvPath(x, y, logLambdas, options): { gcv: number[], edf: number[] }
```

Must reproduce aifn's cubic B-splines on 15 intervals of [−1, 1] with a second-difference penalty. Unblocks **6** files: `selecting-and-assessing-a-model/SelectAndAssess.tsx`, `_shared/problems.ts`, `leave-one-out-cross-validation/LooShortcut.tsx`, `generalised-cross-validation/GcvAgainstLoo.tsx`.

**SP-3. Simulated sample means of a bounded law.**

```ts
// omai-engine/stats
sampleMeans(key, law: Distribution | { kind: 'bernoulli', p } | { kind: 'uniform' } | { kind: 'arcsine' }, n, trials): Float64Array
empiricalTail(means, mu, thresholds, { twoSided: true }): Float64Array
chernoffKlBound(n, p, t, { twoSided: true }): number
```

Unblocks **2** files: `sub-gaussian-random-variables/ProxyTails.tsx`, `bernsteins-inequality/BernsteinVsHoeffding.tsx`.

**SP-4. Kolmogorov-Smirnov details.** `kstest` and `ks2samp` gain `statisticLocation` and `statisticSign` (scipy's
`statistic_location` / `statistic_sign`); `dists.kstwo(n)` (the exact law of the two-sided one-sample D_n with `sf` and
`isf`, scipy's `kstwo`; omai's `kolmogn` is internal); `stats/tests.ks2sampSf(d, m, n, { twoSided })` (the exact
two-sample law, now internal as `ks2Exact`). Unblocks **2** files: `glivenko-cantelli-theorem-and-dkw-inequality/EcdfBand.tsx`, `symmetrisation/GhostSample.tsx`.

**SP-5. Model comparison criteria.**

```ts
// omai-engine/probprog
dic(logLik /* [S, n] or [S] */, logLikAtMean: number | TensorLike)
  : { dic, pD, pV, dicV, meanDeviance, devianceAtMean }
pseudoBmaPlusWeights(pointwise: ArrayLike<number>[], { key, replicates? }): { weights, elpd, se }
  // Dirichlet(1, ..., 1) replicates z_j = n sum_i a_i l_ij, mean of softmax(z) (arviz bb-pseudo-bma)
```

Unblocks **2** files: `bayesian-model-averaging/ModelWeightsAgainstN.tsx`, `deviance-information-criterion/EffectiveParameters.tsx`.

**SP-6. A null law on exact tests.** `TestResult` of exact tests gains `null?: Distribution` (for `binomTest`, the
binomial under H0), so a figure can draw the null without rebuilding it. Optional: the site can build it (see section 3).
Unblocks **1** file: `_shared/twoSample.ts`.

**SP-7. Quasi-random designs and discrepancy.**

```ts
// omai-engine/random
randomShift(key, points): Tensor                 // Cranley-Patterson, mod 1
scrambledHalton(key, n, d, { skip }): Tensor      // random digit permutations, scipy Halton(scramble=True)
// omai-engine/stats (or random)
starDiscrepancy(points): number                   // exact L-infinity star discrepancy
maxGap(values): number                            // largest gap on [0, 1] including the ends
```

Unblocks **1** file: `quasi-random-search/QuasiRandomDesigns.tsx`.

### Learning and model selection (18 files)

**LM-1. Model-selection studies as methods.** Each is a seeded study the site may not assemble in a widget; several run
in the worker (EN-1).

```ts
// omai-engine/learn/model-selection
typeIErrorStudy({ n, repeats, handicap, replicates, alpha })    // stepped, one data set per step; rates, rejections, byRepeats, trueDifference
typeIErrorReplicate(key, { n, handicap, repeats }): { p: Record<TypeITest, number>, trueDifference }
  // McNemar on a hold-out third, 10-fold t, r x 10-fold naive and corrected t, 5x2cv t and F; true difference on fresh data
nestedCvInterval(estimator, data, { folds, repetitions, level, key, loss?: 'squared' | 'zeroOne' })
  : { estimate, interval, se, mse, bias, ncv, cv, inflation, naive: { se, interval } }    // Bates, Hastie and Tibshirani 2024
selectionStudy(key, { generator: { target, noise }, rows, test, fresh, learner: 'pspline' | 'ridge-polynomial', repeats })
  : { perRepeat: { trueError, trainingError, bestScore, nestedScore, testScore }, summary }
boostingAttack(key, { n, k, mechanism: 'exact' | 'rounded' | 'ladder' | 'parameter-free' | 'thresholdout', eta, digits })
  : { reported, fresh, kept: Int32Array, spent }
thresholdLearningCurve(key, problem, { perClass: number[], unlabelled, repeats }): { supervised, semiSupervised }
// omai-engine/learn
optimismSweep(key, { family: 'polynomial' | 'ridge' | 'knn' | 'best-of-noise-features', values, degree,
  target: 'sine' | 'zero', noise, n, repeats })
  : { values, trainError, inSampleError, extraSampleError, optimism, optimismSe, covariancePenalty, df, dfSe, referenceDf }
doubleDescentStudy(key, { n, dimension, noise, kind: 'relu' | 'fourier', ridge, repeats, test, slice, features? })
  : { features, testError, trainError, weightNorm, slice: { t, truth, fits /* [features, slice] */ } }
  // 1 / sqrt(p) scaling; target (beta^T x + sin(2 gamma^T x)) / sqrt(2)
// NestedResult gains folds, innerFolds, innerBestScores (from nested-cross-validation/NestedFolds.tsx)
```

Unblocks **9** files (5 with nothing on omai): `double-descent/DoubleDescentExplorer.tsx`, `_shared/equalLearners.ts`, `_shared/TypeIErrorRates.tsx`, `is-one-classifier-better-than-another/AllTests.tsx` and 5 more.

**LM-2. Preprocessing and calibration.**

```ts
// omai-engine/learn
transformedTargetRegressor({ regressor, transformer: 'log' | powerTransformer({ method: 'box-cox' }) })
  .predictDistribution(x): Distribution      // dists.transformed(base, bijector), with ppf and mean
dirichletCalibration(probabilities /* [n, k] */, labels, { lambda, mu }): Calibrator   // softmax(W ln q + b), ODIR penalty
// omai-engine/learn/preprocessing
whitening({ method: 'pca' | 'zca' | 'cholesky', epsilon, nComponents })   // W = V (Lambda + eps I)^(-1/2) V^T for ZCA
Resampled gains synthetic?: { base: Int32Array, neighbour: Int32Array, gap: Float64Array }   // smote, borderlineSmote, adasyn, variants
```

Unblocks **4** files (1 with nothing on omai): `encoding-targets/TransformedTargetFit.tsx`, `whitening-and-decorrelation/WhiteningPanels.tsx`, `classifier-calibration/ReliabilityMapsExplorer.tsx`, `does-smote-help/DoesSmoteHelpExplorer.tsx`.

**LM-3. Ridge leave-one-out and GCV over a penalty grid.**
`linear.ridgeLoo(x, y, lambdas, { fitIntercept }): { loo, gcv, df, bestLoo, bestGcv }`, from one SVD of the centred
design with leverages 1/n + Σ U² d²/(d² + λ) and an unpenalised intercept. Unblocks **2** files: `empirical-bayes-for-hyperparameters/EvidenceAgainstCrossValidation.tsx`, `cross-validating-a-ridge-penalty/RidgePenaltyCv.tsx`.

**LM-4. Bayesian signed-rank test and SURE.**
`bayesianSignedRankTest(differences, { rope?, key, samples? }): { left, rope, right, samples /* [S, 3] */ }` (Benavoli et
al.); `sure({ y, fit, divergence, sigma2 })` and `softThresholdSure(y, lambdas, sigma2)` = −nσ² + Σ min(y_i², λ²) +
2σ² #{|y_i| > λ}. Unblocks **2** files: `bayesian-comparison-of-classifiers/SignedRankSimplex.tsx`, `steins-unbiased-risk-estimate/SureCurve.tsx`.

**LM-5. Spatial splitters.** `SpatialBlockOptions.origin?: number[]` (anchor the grid at the origin, not the minimum);
`bufferedSplit(splitter, { radius })`; `nndmLeaveOneOut(predictionCoords, { phi?, minTrain? })` and
`knndm(predictionCoords, { nSplits, maxp?, gridSize? })` as splitters reading `input.coordinates`. Unblocks **1** file: `spatial-and-blocked-cross-validation/SpatialBlocks.tsx`.

### Dynamics, signals and time series (11 files)

**DY-1. PDE and operator-learning helpers.**

```ts
// omai-engine/dynamics (or nn)
meshHeatRollout(x: number[], u0: number[], { diffusivity, time, frames, weights: 'geometric' | 'uniform' })
  : { times, states: number[][], steps }   // dt <= 0.4 / (D max(w_left + w_right)), each frame divided evenly
messageWeights(x, weights): { left: number[], right: number[] }          // 'uniform': 1 / mean(h)^2, blind to edge lengths
heatSeriesSolution(series, D, t); evaluateSeries(series, x)
fitPhysicsInformedMultiplier({ train: { input, output }[], virtual, diffusivity, time, levels, weight, ridge })
  : { final: Float64Array, multipliers }; applyModeMultiplier(final, series)
  // per mode a J x J least squares with the backward-Euler residual weighted by each input's energy
// omai-engine/nn (or signal)
fitFourierMultiplier(inputs /* [N, n] */, outputs, { ridge }): { re, im }   // m_k = sum conj(A_ik) B_ik / (sum |A_ik|^2 + ridge)
applyFourierMultiplier(m, inputs): Tensor                                    // any grid length
// omai-engine/linear
ridgeMap(inputs /* [N, n] */, outputs /* [N, k] */, alpha): Tensor /* [n, k] */
```

Unblocks **3** files (2 with nothing on omai): `graph-and-mesh-neural-operators/MeshHeatMessages.tsx`, `physics-informed-neural-operator/PinoSpectrum.tsx`, `operator-learning/HeatOperatorFits.tsx`.

**DY-2. Maps for chaos figures.** `sineMap(r)`, `lyapunovCurve(family, parameters, { x0, keep })` and the scalar fast
path of P-1. Unblocks **2** files: `bifurcations-and-chaos/PlaneMaps.tsx`, `bifurcations-and-chaos/BifurcationDiagram.tsx`.

**DY-3. Control and filtering builders.**

```ts
// omai-engine/dynamics/control
lqgLoopAlgorithm({ a, b, c }, { q, r, w, v }, { k, l }, { feedback: 'estimate' | 'state', x0, xHat0 })
  : Algorithm<{ x, xHat, y, u, cost }>
  // x+ = A x + B u + w, y = C x + v, Cholesky-scaled Gaussian noise from the step key, predictor-form estimator, u = -K xHat
// omai-engine/dynamics/filtering
constantVelocityModel({ dim = 2, dt = 1, q, measurementStd, x0, positionStd, velocityStd }): LinearGaussianModel
  // positions then velocities; Q = q [[dt^3 / 3, dt^2 / 2], [dt^2 / 2, dt]] per axis
```

Unblocks **2** files: `linear-quadratic-gaussian-control/LqgExplorer.tsx`, `kalman-filter/KalmanTracking.tsx`.

**DY-4. Changepoints and alignment.**

```ts
// omai-engine/dynamics/filtering (bocpd)
segment model { kind: 'regression-normal-gamma', dimension, priorScale, alpha, beta } with laggedObservations(y, p)
bocpdPredictiveDensity(model, state, levels, next?): Float64Array
bocpdForecast(model, state, next?): { mean, variance }
runLengthRow(state, length, { convention: 'r0-is-hazard' | 'from-one' })   // aifn: r = 0 carries mass H
mapChangepoints(mapRunLengths, { backtrack: true })
// omai-engine/signal
DtwOptions gain cost?: 'euclidean' | 'squared'    // local (a - b)^2, distance sqrt(g[n-1, m-1]) (UCR suite, tslearn)
lbKeogh(q, c, r, { cost?: 'squared' | 'absolute' }); keoghEnvelope(x, r): { upper, lower }
```

Unblocks **2** files (1 with nothing on omai): `bayesian-online-changepoint-detection/RunLengthPosterior.tsx`, `dynamic-time-warping/DtwAlignmentExplorer.tsx`.

**DY-5. Stability of linear multistep methods.**

```ts
// omai-engine/dynamics/ode
multistepAmplification(alpha: number[], beta: number[], z: ComplexNumber): number   // largest |zeta| of the characteristic polynomial
stabilityRegion({ alpha, beta } | rungeKutta, grid)                                   // accepts linear multistep methods
bdfCoefficients(order): { alpha, beta }
```

Unblocks **1** file: `numerical-ode-solvers/StabilityRegion.tsx`.

**DY-6. Anisotropic mixture truth for diffusion samplers.** `stochastic.gaussianMixtureTruth({ means, stds?: number |
(number | number[])[], covariances?, weights })` (per-axis or full covariances, same verbs); `diffusionSampler` options
gain `start?: TensorLike` and `method: 'rk4'`, and its state gains `evaluations`. Unblocks **1** file (1 with nothing on omai): `denoising-diffusion-implicit-models/DiffusionSamplers.tsx`.

### Tuning (9 files)

**TU-1. Acquisition functions.**

```ts
// omai-engine/tune
maxValueEntropySearch(mean, std, { samples: number | number[], key, best }): Value
  // mean over sampled minima f* of gamma phi(gamma) / (2 Phi(gamma)) - log Phi(gamma), gamma = (mu - f*) / sigma
maxValueSamples(mean, std, { count, key, best }): number[]       // Gumbel samples
multiPointExpectedImprovement(mean, cov, best, { samples, key }): { value, se }   // E[max(best - min_j Y_j, 0)], common random numbers
expectedHypervolumeImprovement(means /* [n, 2] */, stds, front, reference): Tensor /* [n] */  // exact 2-objective EHVI (Emmerich et al.)
```

Unblocks **4** files: `batch-bayesian-optimisation/MultiPointImprovement.tsx`, `entropy-search/MaxValueInformation.tsx`, `multi-objective-bayesian-optimisation/HypervolumeImprovement.tsx`, `acquisition-functions/AcquisitionGallery.tsx`.

**TU-2. Study analysis.**

```ts
// omai-engine/tune (or stats)
fanovaTable(table /* [n1, n2, ...] */, { axes }): { mean, variance, main: { axis, fraction, marginal }[], pairs: { axes, fraction }[] }
greedyPortfolio(table /* [configs, tasks] */, k, { exhaustive }): { order, loss }
leaveOneTaskOut(table, k): { order: number[][], loss /* [T, k] */, mean /* [k] */ }
portfolioLoss(table, members): { loss }; averageRank(table): { order }
expectedMaxOfDraws(scores, budgets: number | number[]): number | number[]   // Dodge et al.
fitPowerLaw(t, y): { a, b, c, at(t): number }                              // least squares for y = a + b t^-c
```

Unblocks **4** files (1 with nothing on omai): `tuning-budgets-in-comparisons/BudgetCurves.tsx`, `learning-curve-extrapolation/PowerLawExtrapolation.tsx`, `hyperparameter-importance/ImportanceOverRange.tsx`, `warm-starting-hyperparameter-optimisation/PortfolioAcrossTasks.tsx`.

**TU-3. Multi-fidelity Gaussian process.** `gp.multiFidelityGp({ kernels? }).fit({ x, fidelity, y })` returning
`{ rho: number[], predict(x, fidelity): { mean, std } }` (Kennedy and O'Hagan, f_t = ρ_(t−1) f_(t−1) + δ_t).
Unblocks **1** file: `multi-fidelity-bayesian-optimisation/TwoFidelityPosterior.tsx`.

### Graphical models, ratings and reinforcement learning (9 files)

**RP-1. Ratings and skill models.**

```ts
// omai-engine/pgm
trueskillEpAlgorithm({ players: { mean, sd }[], matches: { winner, loser, draw? }[], beta?, drawMargin?, tol? })
  : Algorithm<{ means, sds, match, sweep, position, converged }>          // EP over fixed past matches, one update per step
ratingAlgorithm(system, games, n, { initial: number | number[], initialDeviation, c /* RD inflation between periods */,
  kSchedule?, provisionalDeviation?, fixed?: boolean[] })                  // records mean, sd and games per round
ratingScaleMap(a, b): { intercept, slope, offset, spread }; settlingGames(trace, player, { tolerance, hold })
trueskillThroughTime(games, { tau, beta, initial, drawProbability, fixed })
learnerModels(data, { models: ['irt', 'ktm', 'zilm'], maxSteps, key })
  // per model { fit: { ability }, equity: { gap, rmse, groups }, test: { nll } }; ZILM zeros { student, item, posterior, structural, auroc }
```

Must reproduce chess.com's tiered starts, Lichess's provisional RD and FIDE's K by games and rating. Unblocks **4** files (4 with nothing on omai): `trueskill-through-time/TournamentEpExplorer.tsx`, `zero-inflated-learner-models/ZeroInflatedLearnerExplorer.tsx`, `glicko-and-glicko-2/ChessSitesExplorer.tsx`, `skill-rating/SkillTrackingExplorer.tsx`.

**RP-2. Grid worlds and mazes as the figures define them.**

```ts
// omai-engine/environments
gridworld({ width, height, walls, terminals: { x, y, value }[], noise, stepReward, gamma, start, exitValues: 'discounted' })
  // exit value discounted on arrival and shown as V at the terminal; cells y-up (or a cellXY map); noise split sideways
maze(rows: string[], { slip, rewards: { step, goal, trap }, gamma, trapReturnsToStart: true })   // y-up cell index
// omai-engine/rl
greedyRoute(mdp, start, policy, { maxLength }): number[]     // most likely outcome per move, closing loops
// omai-engine/worlds
named maze maps 'room', 'corridors', 'cliff', 'routes' as ASCII rows with S, G, T and #
```

Unblocks **4** files (1 with nothing on omai): `_shared/GridworldPlanner.tsx`, `solving-a-maze/MazeExplorer.tsx`, `solving-a-maze/MazePlanner.tsx`, `solving-a-maze/mazes.ts`.

**RP-3. Switch doubly robust estimator.** `rl.switchDoublyRobust(data, target, model, { tau }): Estimate` (DR where
w_i ≤ τ, the direct method elsewhere). Unblocks **1** file: `off-policy-evaluation/OffPolicyExplorers.tsx`.

### Graph algorithms (7 files)

**GR-1. Rewiring, link prediction, temporal graphs and filters.**

```ts
// omai-engine/graph
fosrRewire(g, k, { iterations? }): { graph, added: [number, number][] }   // Karhadkar et al. 2023
withVirtualNode(g): Graph
splitEdges(key, g, testFraction): { train: Graph, testPositive, testNegative }
linkPredictionScores(g, pairs, { kind: 'common-neighbours' | 'adamic-adar' | 'jaccard' | 'resource-allocation'
  | 'preferential-attachment' }): number[]                            // NetworkX link_prediction
memoryTrace(nodes, dim, events: { source, destination, time, feature }[], update: (self, other, feature, dt) => number[])
  : { memory, lastUpdate, gaps }                                        // or one event per step
timeRespectingReach(nodes, events, origin): boolean[][]; staticReach(nodes, events, origin): boolean[][]
// omai-engine/numerics/approximation
chebyshevInterpolate(f, order, domain?, { kind: 1 | 2 } = { kind: 1 })   // first-kind nodes, numpy chebinterpolate
  // (or nodes: 'first-kind' on graph.chebyshevFilterCoefficients; today both use Chebyshev-Lobatto points)
```

Unblocks **4** files: `oversquashing-and-graph-rewiring/SquashingSensitivity.tsx`, `spectral-graph-convolution/ChebyshevFilter.tsx`, `link-prediction-with-graph-neural-networks/GraphAutoencoderRun.tsx`, `temporal-graph-networks/TemporalMemory.tsx`.

**GR-2. Weisfeiler-Leman refinement across graphs.**

```ts
// omai-engine/graph
weisfeilerLehmanJoint(graphs, { nodeLabels?, rounds?, numbering: 'canonical' })
  : { colours: Int32Array[][] /* [round][graph][node] */, classes, histograms, stable, distinguishedAt }
  // distinct signatures sorted and numbered 0, 1, ... across all graphs
folkloreWeisfeilerLehman2(graphs, { nodeLabels?, rounds? }): { classes, histograms, pairColours, stable, distinguishedAt }
subgraphBag(g, policy: 'node-deleted' | 'edge-deleted' | 'ego', { depth?, markRoot? }): { graph, initial, node }[]
subgraphWeisfeilerLehman(graphs, policy): { subgraphs, distinguished }
```

Unblocks **3** files (2 with nothing on omai): `higher-order-and-subgraph-graph-neural-networks/SubgraphBags.tsx`, `expressive-power-of-message-passing/FailurePairs.tsx`, `weisfeiler-leman-test/ColourRefinement.tsx`.

### Long tail (10 files)

**LT-1. GAMLSS with the Box-Cox Cole-Green family.** `dists/families: gamlssExtended('bccg')` / `gamlssBccg()` (μ
identity or log, σ log, ν identity, with `ppf`); `DistributionalFamily.valid(params): boolean` (or NaN moments instead of a
throw); a fitted GAMLSS with `centiles(x, levels)`, `parameters(x)`, `gaic(k)`, per-parameter edf and a `'local-ml'`
smoothing criterion (Rigby-Stasinopoulos), per RS cycle in the trace; `datasets.growthChart({ n })` with truth
{ μ(a), σ(a), ν(a), centile(a, p) }. Unblocks **2** files (1 with nothing on omai): `generalised-additive-models-for-location-scale-and-shape/GamlssFit.tsx`, `generalised-additive-models-for-location-scale-and-shape/GamlssGenerative.tsx`.

**LT-2. Residual quantiser.**
`numerics/spatial.residualQuantiser(data, { levels, codewords, key, maxIterations? }): { codebooks, encode(x): Int32Array
/* [n, levels] */, decode(codes, levels?), distortionByLevel }` and `codePrefixTree(codes, levels): { prefix, depth, count,
offset, rows }[]`. Unblocks **2** files: `residual-quantised-variational-autoencoder/ResidualStages.tsx`, `residual-quantised-variational-autoencoder/SemanticIdMap.tsx`.

**LT-3. Detection helpers.** `vision.fcosTargets(points, targets, range): { matched, ltrb, positive, centreness }[]`
(smallest containing box, regression-range test, centre-ness) and `vision.roiLevel(w, h, { canonicalScale = 224,
canonicalLevel = 4, min = 2, max = 5 })` (FPN eq. 1, torchvision's `LevelMapper`). Unblocks **2** files: `detection-heads-and-anchors/AnchorMatching.tsx`, `feature-pyramid-network/LevelAssignment.tsx`.

**LT-4. Multiclass SVM and output codes.** `svm.linearSvc({ multiClass: 'crammer-singer', C, maxIter })` (liblinear
`-s 4`) and `outputCode(est, { code: 'exhaustive', decoding: 'loss' | 'euclidean' })`. Unblocks **1** file: `generative-vs-discriminative/DecisionRegionsGallery.tsx`.

**LT-5. Non-convex thresholding.** `optim.proxScad(x, λ, a = 3.7)`, `proxMcp(x, λ, γ = 3)` (Fan and Li 2001; Zhang 2010),
`scadPenalty`, `mcpPenalty` and the ℓ0 penalty λ²/2 · 1[w ≠ 0] whose prox is hard thresholding (also
`hardThreshold(x, s)`, wanted by `sparse-approximation/BasisSparsity.tsx`). Unblocks **1** file: `sparsity-inducing-penalties/ThresholdingRules.tsx`.

**LT-6. Spatial tree internals.** `numerics/spatial` nodes gain `split?: { dim, value }` (k-d), `shell?: [inner, outer]` and
`anchor` (vantage point) and contiguous `order` ranges; `tree.query(q, k, { log: 'events' })` returns
`events: { node, bound, action: 'descend' | 'scan' | 'prune', worst }[]` in visit order. Unblocks **1** file: `_shared/TreeSearch.tsx`.

**LT-7. Counterfactual search records.** `explain.wachterCounterfactual(..., { returnPath: true })` returning `path`;
`faceGraph(data, x, { graph: 'epsilon' | 'knn' | 'kde', epsilon, k, constraints })` returning `{ edges, weights, density }`
and `faceSearch(graph, probabilities, { predictionThreshold, densityThreshold })` returning `{ path, counterfactual, cost,
candidates, index }`; `growingSpheres(..., { record: true })` returning `layers: { inner, outer, enemies }[]`, `samples`,
`evaluations`, `enemy`, `sparse`. Unblocks **1** file: `counterfactual-explanations/CounterfactualExplorer.tsx`.

**LT-8. Smaller wishes from fully migrated files.** These files moved to omai with a few local lines; each line names
the omai function that would remove them.

- `optim`: `newtonAlgorithm({ lineSearch: 'none' })` and an option to keep stepping after a step that raises the
  objective (`logistic-regression/logistic.ts`); `SmoState` gains `objective`, `rho` and `clipped`
  (`_shared/SmoOptimization.tsx`); `simplexLattice(objectives, divisions)` (`ChebyshevReach.tsx`).
- `cluster`: `spectralClustering` params gain `embedding`, `eigenvalues` and `components` (`spectral-clustering/spectral.ts`).
- `stochastic`: `dppAlgorithm(key, l, { phase2: 'basis' | 'rows' })` exposing next-pick probabilities and
  `greedyMapAlgorithm(l, k)` recording gains (`DppSampler.tsx`).
- `logic/ilp`: `minimalSpecialisations(h, x, domains)` and a per-step event on `VersionSpaceState`
  (`CandidateEliminationStepper.tsx`).
- `learn`: `labellingTable(points, cls)` (`ProjectionCount.tsx`); a fold-assignment matrix (`SplitAssignments.tsx`).
- `graph` and `nn`: `adjacencySequence(g, order)` and `sequenceBandwidth(rows)`; `meanPropagation(edgeIndex, x, layers,
sample?)`; `cliqueExpansion(n, hyperedges)` and `hypergraphMeanPass(x, hyperedges)`; `pnaAggregate(x, edgeIndex,
{ aggregators, scalers, delta, epsilon })`.
- `signal` and `timeseries`: velocity of an epicycle series (`EpicycleDrawing.tsx`); a periodic DWT alignment option
  and a discrete cascade (`_shared/wavelets.ts`); a full distance matrix for matrix profiles (`_shared/matrix-profile.ts`);
  `nextPowerOfTwo`; Zwicker's critical bandwidth (`auditory-scales/ScaleComparison.tsx`).
- `rl` / `agents`: a Gittins index by backward recursion (`bayesian-and-frequentist-bandits/GittinsIndex.tsx`).

## 5. Suggested order

1. Bugs B-1 to B-8 (small; B-2 and B-3 keep four files on aifn, the others have workarounds in the site).
2. Performance P-1, P-2, P-3 and P-7 (scalar fast paths), then ST-8 to retire P-6.
3. Datasets DS-1 to DS-8 (82 files; most are small knob additions with exact truths).
4. NF-1 cost models (19 files, pure arithmetic, no training).
5. ST-1 and ST-2 (ILP and rule-learner traces, 24 files), then ST-3 (one BO algorithm for 8 files).
6. TR-1 to TR-3 (small classifiers, generative models, PINNs).
7. SS-1 to SS-3, LM-1 and SP-2, then the remaining requests in section order.

## Coverage

All 292 rows of `gaps-full.txt` are covered: 291 map to at least one request in section 4, 4 to a bug in section 1 (B-2, B-3; B-1 and B-4 to B-8 come from fully migrated files), 18 to the performance table in section 2, 12 to the "already there" list in section 3, and 1 (`part-9-curiosities/_shared/gravity.ts`) only to sections 2 and 3. Rows can map to several sections.

## Found during the Parts V/VI build-out

Writers add one entry per missing general method: signature, what it returns, the notes that use it, and the `_shared`
module standing in for it until the engine has it.

### geometric-deep-learning-1 (2026-12-05)

- [x] **Circular-harmonic steerable basis.** `circularHarmonicBasis(size: number, maxOrder: number, options?: { radial?: (done in 0.1.14, site integrated 2026-12-06)
(m: number, r: number) => number; sigma?: number }): { order: number; part: 'cos' | 'sin'; filter: Tensor<[size,
size]> }[]`, the 2M + 1 filters R_m(r) cos(m phi) and R_m(r) sin(m phi) sampled on a centred pixel grid; and
      `steerCoefficients(coefficients: Tensor<[..., 2M + 1]>, theta: TensorLike): Tensor<[..., 2M + 1]>`, which turns each
      order's (cos, sin) pair by the angle m theta (a block-diagonal rotation). The general form is a steerable kernel basis
      for a subgroup of O(2) and a pair of field types, `e2KernelBasis(group, inRep, outRep, size)`, as in e2cnn/escnn.
      Used by `steerable-and-spherical-networks` (SteerableFilter.tsx). Stand-in:
      `content/notes/part-6-neural-architectures/geometric-deep-learning/_shared/steerable.ts`.
- [ ] **Irreducible representations of SO(3) and O(3).** `sphericalHarmonics(lMax: number, directions: Tensor<[..., 3]>,
options?: { normalize?: boolean; normalization?: 'integral' | 'component' | 'norm' }): Tensor<[..., (lMax + 1)^2]>`
      (real harmonics, differentiable); `wignerD(l: number, rotation: Tensor<[..., 3, 3]>): Tensor<[..., 2l + 1, 2l + 1]>`;
      `clebschGordan(l1, l2, l3): Tensor<[2 l1 + 1, 2 l2 + 1, 2 l3 + 1]>` (real basis); an `Irreps` type with parity
      (`'8x0e + 8x1o + 4x2e'`); and `tensorProduct(irreps1, irreps2, irrepsOut, { weights?: 'shared' | 'external' })`
      with gated and norm nonlinearities, as in e3nn. A `TensorFieldLayer` / NequIP-style interaction block in
      `nn/blocks` on top of them would cover the SE(3)-network notes and machine-learned interatomic potentials. Used by
      `se3-equivariant-networks` (Se3Equivariance.tsx). Stand-in:
      `content/notes/part-6-neural-architectures/geometric-deep-learning/_shared/irreps.ts`, which uses the Cartesian forms
      of orders 0 to 2 (number, vector, traceless symmetric matrix; dot, cross and symmetric-part products) and a
      hand-composed two-layer tensor field network with engine `mlp` radial networks.

### self-supervision-1 (2026-12-05)

- [ ] **Self-supervised image augmentations.** Data modifiers in `omai-engine/data` next to `withRandomCrop`:
      `withRandomResizedCrop(input, { size, scale?: [low, high], ratio?: [low, high], key })` (area fraction and aspect
      ratio, resized back to `size`, torchvision RandomResizedCrop); `withColourJitter(input, { brightness?, contrast?,
saturation?, hue?, p?, key })` (factors drawn from [1 - b, 1 + b] and a hue shift up to h of a turn, applied with
      probability p, torchvision ColorJitter order); `withRandomGreyscale(input, { p, key })`; `withGaussianBlur(input, {
sigma: [low, high], kernelFraction?, p?, key })`; `withSolarize(input, { threshold?, p?, key })`; and a
      `twoViews(input, pipeline, key)` helper that returns both views of every image with their latents. Each returns the
      drawn parameters in `truth.latents`. Used by `data-augmentation-for-self-supervision` (AugmentationShortcuts.tsx).
      Stand-in: `content/notes/part-5-learning-paradigms/representation-learning/self-supervision/_shared/augmentation-study.ts` (colour jitter and greyscale on engine `rgbToHsv` / `hsvToRgb`;
      fixed-size crops only).
- [x] **Patch-mask samplers for masked image modelling.** `patchMask(key, { grid: number | [rows, cols], ratio: number, (done in 0.1.14, site integrated 2026-12-06)
strategy: 'random' | 'block' | 'grid', minBlock?: number, aspect?: [low, high] }): Tensor<[rows, cols], 'bool'>`
      (random without replacement as in MAE, BEiT's block-wise sampler, grid-wise keeping a regular lattice), plus
      `maskToPixels(mask, patch)` and `visibleIndices(mask)` for a ViT encoder that drops masked tokens. Used by
      `masked-image-modelling` (PatchMasking.tsx). Stand-in: `content/notes/part-5-learning-paradigms/representation-learning/self-supervision/_shared/patch-masking.ts`.
- [x] **Self-distillation loss with centring and sharpening.** `selfDistillationLoss(studentLogits: Tensor<[..., B, (done in 0.1.14, site integrated 2026-12-06)
K]>, teacherLogits: Tensor<[..., B, K]>, { studentTemperature, teacherTemperature, centre?: Tensor<[K]> }): Value`
      (cross-entropy from the centred, sharpened teacher softmax to the student softmax, gradient stopped on the teacher)
      and `updateCentre(centre, teacherLogits, momentum)`; the multi-crop pairing (every student crop against every
      teacher crop but its own) as an option. Used by `self-distillation-and-dino` (DinoCollapse.tsx). Stand-in:
      `content/notes/part-5-learning-paradigms/representation-learning/self-supervision/_shared/dino-toy.ts` (composed from engine `crossEntropy`, `softmax` and `incrementalUpdate`).

### theory-of-representation-learning-1 (2026-12-05)

- [ ] **Nonlinear ICA by auxiliary-variable contrastive learning.** `timeContrastiveLearning.with({ features: Module,
segments: number, epochs, learningRate }).fit({ x, segment }, { key })` returning the feature extractor, the
      segment classifier and `transform(x)` (features followed by linear ICA, matched to the sources' sufficient
      statistics), with `generalisedContrastiveLearning` taking any auxiliary `u` (contrast pairs `(x, u)` against
      `(x, u*)`) and `permutationContrastiveLearning` taking time lags. A matching dataset
      `nonstationaryMixture(key, { sources, segments, perSegment, layers, family: 'laplace' | 'gaussian' })` with the
      sources, segment labels and an invertible leaky-ReLU mixing in `truth`. Used by
      `nonlinear-independent-component-analysis` (NonlinearIca.tsx). Stand-in: `content/notes/part-5-learning-paradigms/representation-learning/theory-of-representation-learning/_shared/nonlinear-ica.ts` (composed
      from engine `mlp`, `fit`, `crossEntropy`, `fastIca`, `laplace`).
- [x] **Disentanglement metrics.** `disentanglementMetrics(z: Tensor<[n, d]>, factors: Tensor<[n, k]>, { bins?, regressor?: (done in 0.1.14, site integrated 2026-12-06)
'linear' | 'lasso' | 'forest' })` returning MIG, DCI disentanglement, completeness and informativeness (with the
      importance matrix), SAP and modularity, plus the intervention scores `betaVaeScore(encoder, sampler, { pairs,
points })` and `factorVaeScore(encoder, sampler, { groupSize, votes })`, where `sampler(key, n, { fixed?: [factor,
level] })` draws factors and inputs. Used by `disentanglement-metrics` (DisentanglementScores.tsx). Stand-in:
      `content/notes/part-5-learning-paradigms/representation-learning/theory-of-representation-learning/_shared/disentanglement-metrics.ts` (composed from engine `plugInMutualInformation`, `plugInEntropy`, `lstsq`,
      `corrcoef`, `multinomial`).
- [ ] **A labelled latent-factor image dataset.** `latentFactors(key, { factors: [{ name, levels }], render: 'blob' |
'sprite', size })` in the style of dSprites, returning images, factor levels and a `sampleWithFixed(factor, level)`
      helper for intervention-based metrics. Would replace the closed-form encoders of the metrics figure with a trained
      VAE. Used by `disentangled-representations` (RotatedTraversal.tsx). Stand-in: `content/notes/part-5-learning-paradigms/representation-learning/theory-of-representation-learning/_shared/blob-factors.ts` (a
      two-factor Gaussian blob renderer).

### embeddings-of-structured-data-1 (2026-12-05)

- [x] **NetMF.** `walkMatrix(graph, { window, negatives }): Tensor<[n, n]>`, the closed form (done in 0.1.14, site integrated 2026-12-06)
      `vol(G) / (b T) · (P + … + P^T) D⁻¹` that DeepWalk's skip-gram factorises (Qiu et al. 2018), and
      `netmf(graph, { window, negatives, dimension, eigenpairs? }): { embedding: Tensor<[n, d]>, singularValues }` (truncated
      log `log max(M, 1)`, rank-d SVD, `U_d Σ_d^{1/2}`; the large-window variant from the top eigenpairs of
      `D^{-1/2} A D^{-1/2}`). Used by `node-embeddings` (SimilarityEmbedding.tsx) and
      `graph-embedding-as-matrix-factorisation` (NetmfConvergence.tsx). Stand-in: `content/notes/part-5-learning-paradigms/representation-learning/embeddings-of-structured-data/_shared/graphs.ts` (`netmfMatrix`,
      `truncatedLog`, `svdEmbedding`, `spectralEmbedding`) and `content/notes/part-5-learning-paradigms/representation-learning/embeddings-of-structured-data/_shared/netmf.ts`.
- [x] **DeepWalk / node2vec embedding.** `node2vecEmbedding(graph, { p, q, walksPerNode, length, window, dimension, (done in 0.1.14, site integrated 2026-12-06)
negatives, epochs }, key): { vectors: Tensor<[n, d]>, contexts: Tensor<[n, d]> }` (walks by `node2vecWalks`, skip-gram
      by `trainWord2vec` with node ids as tokens, rows in node order), and `walkCooccurrence(walks, n, window): { counts,
total }` for the pair statistics. Used by `random-walk-embeddings` (WalkEmbedding.tsx) and
      `graph-embedding-as-matrix-factorisation` (NetmfConvergence.tsx). Stand-in: `content/notes/part-5-learning-paradigms/representation-learning/embeddings-of-structured-data/_shared/deepwalk.stage.ts` and
      `walkCooccurrence`, `empiricalWalkMatrix` in `content/notes/part-5-learning-paradigms/representation-learning/embeddings-of-structured-data/_shared/graphs.ts`.
- [ ] **More knowledge-graph models and losses.** `trainKg` / `kgScore` models `'transh'` (unit normal + translation per
      relation), `'transr'` (projection matrix `k × d` per relation), `'rescal'` (full `d × d` matrix), `'cp'` and
      `'simple'` (separate head and tail tables, reciprocal relations), `'tucker'` (shared core `d_e × d_r × d_e`); a
      `loss: 'cross-entropy'` that scores every entity as a candidate (1-N scoring), self-adversarial weighting of negatives
      (`adversarialTemperature`), Bernoulli head-or-tail corruption, fresh corruptions every step (today they are drawn once),
      and an N3 regulariser. Used by `translational-and-rotational-knowledge-graph-models` and
      `bilinear-and-tensor-factorisation-knowledge-graph-models` (their figures use only TransE, RotatE, DistMult and
      ComplEx, which the engine has). Stand-in: none.
- [ ] **Graph self-supervised objectives.** `dgiLoss(encode, x, edgeIndex, discriminator, key)`,
      `graceLoss(encode, x, edgeIndex, head, { edgeDrop, featureMask, temperature }, key)`,
      `graphMaeLoss(encode, decode, x, edgeIndex, token, { maskRate, gamma }, key)` and `bgrl` (EMA target), with the
      augmentations `dropEdges(edgeIndex, p, key)` and `maskFeatures(x, p, key)`; each returns a `Value` for `fit`. Used
      by `self-supervised-learning-on-graphs` (GraphPretraining.tsx). Stand-in:
      `content/notes/part-5-learning-paradigms/representation-learning/embeddings-of-structured-data/self-supervised-learning-on-graphs/pretrain.stage.ts` (composed from `GCNConv`, `Bilinear`, `Linear`,
      `infoNce`, `binaryCrossEntropyWithLogits`, `fit`).

### embeddings-of-structured-data-2 (2026-12-05)

- [ ] **Poincaré-ball operations (part of NF-12).** `mobiusAdd(u, v, { curvature? })`, `poincareDistance(u, v, {
curvature? })` with its gradient (Nickel and Kiela 2017, eq. 4), `expMap(x, v)` / `logMap(x, y)`, `geodesic(u, v,
steps)` as points along the arc, `projectToBall(x, eps = 1e-5)`, and the Lorentz-model counterparts (`lorentzInner`,
      `lorentzDistance`, `lorentzToPoincare`); each on numbers, tensors and traced values, so `fit` can train on the ball.
      Used by `hyperbolic-and-non-euclidean-embeddings` (TreeDistortion.tsx, PoincareTraining.tsx). Stand-in:
      `content/notes/part-5-learning-paradigms/representation-learning/embeddings-of-structured-data/_shared/hyperbolic.ts`
      (`mobiusAdd`, `poincareDistance`, `poincareDistanceGradient`, `geodesicArc`).
- [x] **Riemannian optimisers.** `riemannianSgd({ rate, manifold: 'poincare' | 'lorentz' | 'sphere', retraction?: (done in 0.1.14, site integrated 2026-12-06)
'project' | 'exp' })` and `riemannianAdam` (Bécigneul and Ganea 2019) as optimisers for `fit`, rescaling the
      Euclidean gradient by the inverse metric (`(1 - ‖θ‖²)² / 4` on the ball) and retracting onto the manifold. Used by
      `hyperbolic-and-non-euclidean-embeddings` (PoincareTraining.tsx). Stand-in: `riemannianStep` in
      `content/notes/part-5-learning-paradigms/representation-learning/embeddings-of-structured-data/_shared/hyperbolic.ts`.
- [ ] **Tree embeddings and distortion.** `sarkarEmbedding(tree, { tau }): number[][]` (Sarkar 2011: root at the
      origin, children at hyperbolic distance tau spread evenly in angle by Möbius isometries) and `embeddingDistortion(
graphDistances, z, metric): { average, worst }` (Sala et al. 2018: mean of |s·ρ − 1| with least-squares scale s, and
      max ρ / min ρ). Used by `hyperbolic-and-non-euclidean-embeddings` (TreeDistortion.tsx, distortion.stage.ts). Stand-in:
      `sarkarEmbedding`, `distortion`, `balancedTreeOf` in
      `content/notes/part-5-learning-paradigms/representation-learning/embeddings-of-structured-data/_shared/hyperbolic.ts`.
- [x] **Poincaré embeddings.** `poincareEmbedding(pairs, n, { geometry: 'poincare' | 'lorentz' | 'euclidean', dimension, (done in 0.1.14, site integrated 2026-12-06)
epochs, rate, negatives, burnIn, burnInFactor = 0.1 }, key, onEpoch?): { embedding: Tensor<[n, d]>, loss: number[] }`
      (Nickel and Kiela 2017: softmax over the distance to the positive and sampled non-related nodes, uniform init in ±0.001,
      Riemannian SGD), with `transitiveClosure(tree)` and `reconstructionScores(z, related, metric): { meanRank, map }`.
      Used by `hyperbolic-and-non-euclidean-embeddings` (PoincareTraining.tsx via training.stage.ts). Stand-in:
      `poincareEmbedding`, `transitiveClosure`, `reconstruction` in
      `content/notes/part-5-learning-paradigms/representation-learning/embeddings-of-structured-data/_shared/hyperbolic.ts`.
      A product-space variant (Gu et al. 2019: spherical, Euclidean and hyperbolic factors with learned curvatures) would
      serve the mixed-curvature section of the same note.

### foundations-of-representation-learning-1 (2026-12-05)

- [x] **Intrinsic-dimension estimators.** `intrinsicDimension(x: TensorLike, options?: { method?: 'twoNn' | 'mle' | (done in 0.1.14, site integrated 2026-12-06)
'mleCorrected' | 'correlation'; k?: number | readonly number[]; discard?: number; metric?: DistanceMetric }):
{ dimension: number; local?: number[]; curve?: { k: number[]; dimension: number[] }; fit?: { logRatio: number[];
logSurvival: number[] } }`, built on `kNearest`: TwoNN (Facco et al. 2017; the slope through the origin of
      -log(1 - F) against log(r2 / r1), discarding the largest `discard` share of ratios, default 0.1), the Levina-Bickel
      maximum-likelihood estimate at each k (per point and averaged, with the MacKay-Ghahramani option of averaging inverse
      estimates), and the Grassberger-Procaccia correlation dimension; the scikit-dimension `TwoNN`, `MLE` and `CorrInt`
      estimators. Used by `manifold-hypothesis-and-intrinsic-dimension` (IntrinsicDimension.tsx). Stand-in:
      `content/notes/part-5-learning-paradigms/representation-learning/foundations-of-representation-learning/_shared/intrinsic-dimension.stage.ts`.
- [ ] **Two-view latent-factor dataset.** `twoViews`, a `DatasetGenerator` in `omai-engine/datasets` with knobs
      `{ n, shared: number; private: number[]; dimensions: number[]; privateScale; noise; mixing: 'linear' | 'mlp' }`:
      shared standard normal factors and private factors per view, mixed into each view by a fixed random linear map or
      random MLP, plus isotropic noise; `truth.latents` holds the shared and private factors and `truth.extra` the mixing
      matrices, so a figure can mark the signal and nuisance directions. The standard toy for CCA, deep CCA, co-training
      and multi-view contrastive learning. Used by `multi-view-representation-learning` (TwoViewCca.tsx). Stand-in:
      `content/notes/part-5-learning-paradigms/representation-learning/foundations-of-representation-learning/_shared/two-views.ts`
      (linear mixing in two dimensions, one shared and one private factor per view).

### text-and-sequence-representations-1 (2026-12-05)

- [x] **BERT-style masking sampler.** `maskTokens(ids: TensorLike, options: { rate: number; maskId: number; vocabulary: (done in 0.1.14, site integrated 2026-12-06)
number; keep?: number; random?: number; ignoreIndex?: number; perSequence?: number }, key: Key): { input: Tensor;
targets: Tensor; positions: number[] }` in `omai-engine/text` (or `nn`): choose `rate` of the positions (or exactly
      `perSequence` per row), replace each by `maskId` with probability `1 - keep - random` (BERT's 0.8), by a uniform
      random token with probability `random` (0.1) or leave it (`keep`, 0.1), and return targets holding the original token
      at the chosen positions and `ignoreIndex` (default -1, as `crossEntropy` takes) elsewhere. Used by
      `contextual-word-embeddings` (SenseSplit.tsx). Stand-in:
      `content/notes/part-5-learning-paradigms/representation-learning/text-and-sequence-representations/_shared/contextual.stage.ts`
      (one position per sentence, inline).
- [ ] **Span mask sampler.** `spanMask(length: number, options: { startRate: number; span: number } | { rate: number;
meanSpan: number }, key: Key): boolean[]`: wav2vec 2.0 / HuBERT span starts (`p = 0.065`, `M = 10`) or the
      geometric-run masks of Zerveas et al. (mean run 3, 15% masked). Needed for any masked-prediction figure on audio or
      time series. Used by: none yet (`audio-and-speech-representations` and `time-series-representation-learning` compute
      the masked share in prose only). Stand-in: none.
- [x] **Reciprocal rank fusion.** `reciprocalRankFusion(scores: TensorLike[] | number[][][], options?: { k?: number; (done in 0.1.14, site integrated 2026-12-06)
weights?: number[] }): Tensor` in `omai-engine/search`: fused score `sum_l w_l / (k + rank_l(d))` per query and
      document, from score matrices (higher is better) with ties ranked by index, default `k = 60` (Cormack et al., 2009).
      Used by `text-embedding-models` (DenseVersusLexical.tsx) and `matryoshka-and-compressed-embeddings`. Stand-in:
      `content/notes/part-5-learning-paradigms/representation-learning/text-and-sequence-representations/_shared/retrieval.ts`
      (`reciprocalRankFusion`).
- [x] **Matryoshka loss.** `matryoshkaLoss(q: Value, k: Value, options: { nested: number[]; weights?: number[]; (done in 0.1.14, site integrated 2026-12-06)
temperature?: number; normalise?: boolean }): Value` in `omai-engine/losses`: the weighted mean of `infoNce` on the
      prefixes `sliceAxis(q, 1, 0, m)`, `sliceAxis(k, 1, 0, m)` for every `m` in `nested`, each prefix renormalised
      (Kusupati et al., 2022). Used by `matryoshka-and-compressed-embeddings` (NestedPrefixes.tsx). Stand-in:
      `content/notes/part-5-learning-paradigms/representation-learning/text-and-sequence-representations/_shared/matryoshka.stage.ts`
      (inline in `fit`).
- [ ] **Binary embedding codes and Hamming ranking.** `binaryCodes(x: TensorLike): Uint32Array[]` (sign bits packed 32
      per word) and `hammingSimilarities(queries, codes): Tensor` (bits that agree, via XOR and popcount) in
      `omai-engine/search` or `numerics/spatial`, plus `rescore(candidates, scores, k)` for the binary-then-float rescoring
      pass (Shakir, Aarsen and Lee, 2024). Used by `matryoshka-and-compressed-embeddings` (NestedPrefixes.tsx). Stand-in:
      `content/notes/part-5-learning-paradigms/representation-learning/text-and-sequence-representations/_shared/matryoshka.stage.ts`
      (`agreeingBits` on unpacked signs, top-40 asymmetric rescoring inline).
- [ ] **Extra negatives in `infoNce`.** An option `extraNegatives?: Value` (`[B, d]` or `[B, n, d]`) that adds explicit
      negatives, such as mined hard negatives, to the in-batch keys rather than replacing them: today `negatives` excludes
      the in-batch keys, so a dense-passage-retrieval loss (in-batch plus one hard negative per query) has to be written by
      hand. Used by: `text-embedding-models` (its hard-negative variant was dropped). Stand-in: none.
- [ ] **Temporal window-pair sampler.** `windowPairs(series: TensorLike, options: { window: number; batch: number;
neighbourhood: number; negatives?: 'batch' | 'far'; minDistance?: number }, key: Key): { anchors: Tensor; positives:
Tensor; starts: number[]; offsets: number[] }` in `omai-engine/timeseries`: anchor windows at uniform random starts
      and positives whose start lies within `neighbourhood` steps (TNC, T-Loss), clamped to the series. Used by
      `time-series-representation-learning` (TemporalNeighbours.tsx). Stand-in:
      `content/notes/part-5-learning-paradigms/representation-learning/text-and-sequence-representations/_shared/neighbourhood.stage.ts`
      (inline).
- [ ] **Regime-switching oscillator series.** A `DatasetGenerator` `oscillatorRegimes` in `omai-engine/datasets` with
      knobs `{ length; periods: number[]; meanDuration; noise; amplitude? }`: a sine wave whose period switches between
      regimes after geometric durations, with a fresh random phase at every switch, so all regimes share mean and variance
      and only the rhythm tells them apart; `y` the regime. Complements `regimeSwitching` (which differs in mean and
      variance). Used by `time-series-representation-learning` (TemporalNeighbours.tsx). Stand-in:
      `content/notes/part-5-learning-paradigms/representation-learning/text-and-sequence-representations/_shared/regimes.ts`.
- [x] **`kMeans` hyperparameter space stops at 20 clusters.** `kMeans` and `miniBatchKMeans` declare `hyperSpace: (done in 0.1.14, site integrated 2026-12-06)
nClusters int(1, 20)`, so `kMeans.with({ nClusters: 25 }).fit(...)` throws "the configuration is outside the method's
      space". Acoustic-unit discovery (HuBERT uses 100 and 500), vector quantisation codebooks and bag-of-words vocabularies
      need hundreds. Widen the space (or let `.with` exceed it). Used by `audio-and-speech-representations`
      (AcousticUnits.tsx). Stand-in:
      `content/notes/part-5-learning-paradigms/representation-learning/text-and-sequence-representations/_shared/units.stage.ts`
      (`initialCentres` + `lloydAlgorithm` + `runAlgorithm` + `nearestCentres`).
- [x] **Cluster-label purity scores.** `purity(labelsTrue, labelsPred): { purity: number; inversePurity: number }` in (done in 0.1.14, site integrated 2026-12-06)
      `omai-engine/metrics`: the share of items whose class is their cluster's commonest class, and the share whose cluster
      is their class's commonest cluster (HuBERT's phone and cluster purity; homogeneity already gives PNMI). Used by
      `audio-and-speech-representations` (AcousticUnits.tsx). Stand-in:
      `content/notes/part-5-learning-paradigms/representation-learning/text-and-sequence-representations/_shared/units.stage.ts`
      (inline).
- [ ] **Formant speech synthesiser.** `formantSpeech` in `omai-engine/datasets` (or `signal/audio`): utterances of
      vowels (a harmonic series on a pitch, shaped by formant resonances scaled by a vocal-tract factor), fricatives
      (high-passed noise) and silence, by speakers with their own pitch, formant scale and loudness, with sample-level phone
      labels; knobs `{ speakers; utterances; phonesPerUtterance; variation; noise; sampleRate }`. Gives labelled frames for
      feature, unit-discovery and speaker figures without recorded audio. Used by `audio-and-speech-representations`
      (AcousticUnits.tsx). Stand-in:
      `content/notes/part-5-learning-paradigms/representation-learning/text-and-sequence-representations/_shared/speech.ts`.

### foundation-models-1 (2026-12-05)

- [ ] **Adapting a pretrained encoder by route** (the spec's `representationProbe`).
      `adaptPretrained(encoder: Module, data, { route: 'probe' | 'fine-tune' | 'probe-then-fine-tune' | 'scratch'; head:
(key: Key) => Module; loss; optimizer: Optimiser; epochs; probeEpochs?; layerDecay?: number; key }): { model:
Sequential; probeHead?: Params; losses: number[] }` in `omai-engine/nn` (training): the linear probe freezes the encoder
      (`requiresGrad(false)`) and trains a fresh head; fine-tuning trains both from a fresh head; probing then fine-tuning
      (LP-FT) starts fine-tuning from the trained probe's head; `layerDecay` builds per-layer learning rates
      rate × decay^(L − l) with `multiTransform` (ELECTRA and BEiT style). Every transfer figure needs the same four routes
      with the same bookkeeping. Used by `transfer-learning-and-fine-tuning` (FrozenOrFineTuned.tsx) and
      `robustness-and-calibration-of-pretrained-representations` (ShiftedAccuracy.tsx). Stand-in:
      `content/notes/part-5-learning-paradigms/representation-learning/foundation-models/_shared/two-domain.ts` (`adapt`,
      `probeHead`, `network`; WiSE-FT through `incrementalUpdate`).

### evaluating-representations-1 (2026-12-05)

- [x] **A fast multiclass linear probe.** `probeAccuracy` in `omai-engine/explain` takes 360 ms on 480 rows of 12 (done in 0.1.14, site integrated 2026-12-06)
      features with 3 classes, and did not finish in 3 minutes on 76 features; a probe fitted with nn `fit` (`Linear`,
      `crossEntropy`, an L2 penalty and L-BFGS phases) reaches the same test accuracy (0.951) in 20 ms. Sketch:
      `probeAccuracy(x, labels, { key, testFraction?, alpha?, solver?: 'newton' | 'lbfgs', maxIter?, hidden?: number })`
      with an L-BFGS default for more than a few features, and `hidden` for a one-hidden-layer MLP probe of chosen width
      (Hewitt and Liang's capacity axis); plus `trainProbe(x, labels, { classes, rows?, alpha, maxIter, key }): { logProbs(x),
accuracy(x, labels), weights, bias }` for callers that need the fitted probe. Used by `probing-classifiers`
      (ProbeCapacity.tsx) and `effective-rank-and-representation-geometry` (GeometryPanel.tsx). Stand-in:
      `content/notes/part-5-learning-paradigms/representation-learning/evaluating-representations/_shared/probes.ts`
      (`trainProbe`, `splitRows`).
- [x] **Online (prequential) codelength of a probe** (Voita and Titov's MDL probing). (done in 0.1.14, site integrated 2026-12-06)
      `onlineCodelength(x, labels, { classes, blocks?: number[] (default [0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.0625,
0.125, 0.25, 0.5, 1]), probe options, key }): { bits: number; perBlock: number[]; uniformBits: number; compression:
number }` in `omai-engine/explain`: the first block coded uniformly, each later block with a probe trained on all
      earlier ones. Used by `probing-classifiers` (ProbeCapacity.tsx). Stand-in: `_shared/probes.ts` above
      (`onlineCodelength`, `ONLINE_BLOCKS`).
- [x] **CCA-family representation similarity, beside `learn.cka`.** `canonicalCorrelations(x, y, { tolerance? }): (done in 0.1.14, site integrated 2026-12-06)
number[]` (all of them at once: centre, take orthonormal bases of both column spaces by SVD, return the singular values
      of Qxᵀ Qy), `meanCca(x, y)`, `svcca(x, y, { energy = 0.99 })` (Raghu et al.: keep the singular directions that hold
      `energy` of each representation's variance, then the mean canonical correlation) and `pwcca(x, y)` (Morcos et al.:
      canonical correlations weighted by how much of x each canonical variate accounts for) in `omai-engine/learn`.
      `decomposition.cca` (NIPALS) agrees to three decimals but takes 140 to 270 ms per pair of 16-unit layers against 3 ms
      for the closed form, too slow for a 6 by 6 matrix of layers under two indices. Used by
      `representation-similarity-measures` (LayerSimilarity.tsx). Stand-in: `_shared/similarity.ts`
      (`canonicalCorrelations`, `meanCca`, `svcca`; no PWCCA yet).
- [x] **Orthogonal Procrustes similarity.** `procrustesSimilarity(x, y): number` in `omai-engine/learn`: centre both (done in 0.1.14, site integrated 2026-12-06)
      representations, scale each to unit Frobenius norm and return the nuclear norm of Xᵀ Y (Ding et al.'s orthogonal
      Procrustes distance is 2 − 2 times it). Used by `representation-similarity-measures` (LayerSimilarity.tsx).
      Stand-in: `_shared/similarity.ts` (`procrustesSimilarity`, through `numerics/geometry.orthogonalProcrustes`).
- [x] **Anisotropy and centred effective rank.** `anisotropy(z): number` in `omai-engine/learn` beside (done in 0.1.14, site integrated 2026-12-06)
      `effectiveRank`, `alignment` and `uniformity`: the mean cosine similarity over all pairs of distinct rows
      (Ethayarajh's baseline). And `effectiveRank(z, { centre?: boolean; varianceFloor?: number })`, returning 0 when the
      total variance is below the floor, so a fully collapsed encoder's numerical noise does not read as full rank. Used by
      `effective-rank-and-representation-geometry` (GeometryPanel.tsx). Stand-in:
      `_shared/embedding-geometry.ts` (`anisotropy`; centring and the floor in `geometryRun`).

### geometric-deep-learning-2 (2026-12-05)

- [x] **PCA frames, canonicalisation and frame averaging.** In `omai-engine/nn` (or a new `omai-engine/symmetry`): (done in 0.1.14, site integrated 2026-12-06)
      `pcaFrames(points: Tensor<[..., n, d]>, options?: { group?: 'O' | 'SO'; translate?: boolean }): { rotations:
Tensor<[..., k, d, d]>; origins: Tensor<[..., d]>; eigenvalues: Tensor<[..., d]> }`, the k = 2^d (O(d)) or 2^(d-1)
      (SO(d)) frames of Puny et al. from the centroid and every sign choice of the covariance eigenvectors;
      `canonicalPose(points, { group, sign?: 'third-moment' })`, the one frame whose axes point along positive third
      moments (equivariant, unlike `eigh`'s largest-entry-positive convention); `toFrame(points, rotation, origin)` for
      R^T (x - t); and `frameAverage(f, x, frames, { output?: 'invariant' | 'equivariant' })`, which batches the frame
      copies through `f` and averages (turning equivariant outputs back by each frame). Later: learned canonicalisers
      (an equivariant network scoring poses) and weighted frames. Used by `canonicalisation-and-frame-averaging`
      (SymmetrisedClassifier.tsx). Stand-in:
      `content/notes/part-6-neural-architectures/geometric-deep-learning/_shared/frames.ts` (2-D, SO(2): `pcaOf` with a
      batched `eigh`, `frameSet`, `canonicalFrame`, `inFrame`; the averaging is in `_shared/symmetrisation.ts`).

### multimodal-representations-1 (2026-12-05)

- [x] **Sigmoid contrastive loss (SigLIP).** In `omai-engine/losses`, beside `clipLoss`: (done in 0.1.14, site integrated 2026-12-06)
      `sigmoidContrastive(imageEmbeddings: Tensor<[n, d]>, textEmbeddings: Tensor<[n, d]>, options?: { logitScale?: number |
Value; bias?: number | Value; normalise?: boolean; reduction?: 'mean' | 'sum' | 'none' }): Value`, the sum over all n²
      pairs of -log sigmoid(z_ij (t x_i . y_j + b)) with z = +1 on the diagonal and -1 elsewhere, divided by n (Zhai et al.,
      2023); `none` returns the n x n matrix of terms, and the scale and bias may be learned Values. A chunked form that
      takes the text embeddings block by block would mirror the paper's device ring. Used by
      `contrastive-language-image-pretraining-variants` (SoftmaxVsSigmoid.tsx). Stand-in:
      `content/notes/part-5-learning-paradigms/representation-learning/multimodal-representations/_shared/pair-losses.ts`
      (`sigmoidPairLoss`, `binaryCrossEntropyWithLogits` against `eye(n)` summed and divided by n).
- [ ] **Frozen and pretrained towers in the dual-encoder trainer.** Extends `contrastiveDualEncoder` (listed above):
      accept initial parameters for either tower, `freeze?: 'a' | 'b'` (a frozen tower's embeddings computed once), a
      fixed or learned temperature and an `onCheckpoint(step, params)` callback, so that LiT (a locked image tower) and
      ImageBind-style binding (a new tower trained against a frozen tower of a trained space) are single calls. Used by
      `modality-gap` (GapExplorer.tsx via `_shared/modality-gap.stage.ts`) and `multimodal-embedding-spaces`
      (BindingThroughImages.tsx via `_shared/binding.stage.ts`). Stand-in:
      `content/notes/part-5-learning-paradigms/representation-learning/multimodal-representations/_shared/two-tower.ts`
      (`makeTower`, `trainPairs` with `trainA` and `trainB`, `embed`).

### self-supervision-2 (2026-12-05)

- [x] **BERT-style masking sampler (second user).** The `maskTokens` entry of text-and-sequence-representations-1 above (done in 0.1.14, site integrated 2026-12-06)
      would also serve `masked-language-modelling` (MaskAndPredict.tsx via `_shared/mask-predict.stage.ts`), which needs
      the per-position selection rate, the 80/10/10 split and at least one selected position per row. Stand-in:
      `content/notes/part-5-learning-paradigms/representation-learning/self-supervision/_shared/mask-predict.ts` (engine
      `uniform`, `randint` and `categorical` draws inside the training loop).
- [x] **Fast multinomial logistic regression for probes.** Not a missing method but a speed gap: `multinomial({ alpha: (done in 0.1.14, site integrated 2026-12-06)
1e-3, maxIter: 30 }).fit({ x, y })` from `omai-engine/linear` took 13.6 s in node on 2,100 rows of 16 features and 4
      classes (the same data takes 0.02 s for four ridge `linearModel` fits). A linear probe is fitted once per layer and
      per setting, so figures need it under about 50 ms: an L-BFGS or a Newton solver that skips the covariance unless the
      Wald table is asked for would do. Used by `autoregressive-pretraining-as-representation-learning`
      (NextTokenBeliefs.tsx via `_shared/next-token-probes.stage.ts`), which uses one ridge regression per class instead.

### structured-dynamics-1 (2026-12-05)

- [x] **Batched `LagrangianNet` accelerations.** `LagrangianNet` and `lagrangianField` (`omai-engine/nn/blocks`, (done in 0.1.14, site integrated 2026-12-06)
      `omai-engine/dynamics`) evaluate the Euler-Lagrange acceleration one row at a time: 61 ms for a forward pass on 50
      states, too slow to train in a figure. Because each row's Lagrangian depends on that row only, the gradient and the
      velocity rows of the Hessian can be taken for the whole batch at once, with one nested `grad` of `sum(L(states))`
      per degree of freedom, followed by a batched $d \times d$ solve. Sketch:
      `lagrangianAccelerations(L: (states: Value) => Value, states: Value /* [B, 2d] */): Value /* [B, d] */` and
      `lagrangianEnergy(L, states): Value /* [B, 1], v·∂L/∂v − L */`, with `LagrangianNet.apply` built on them (an option
      for a structured `½ vᵀM(q)v − V(q)` form with a Cholesky mass matrix, as in DeLaN, would help too). One Adam step
      on 128 states with a 16-16 softplus network then takes about 5 ms. Used by `lagrangian-neural-network`
      (BeadRollouts.tsx via `lagrangian.stage.ts`). Stand-in for one degree of freedom:
      `content/notes/part-6-neural-architectures/scientific-machine-learning/structured-dynamics/_shared/lagrangian.ts`
      (`lagrangianAccelerations`, `lagrangianEnergyAt`).
- [x] **Euler-Maruyama transition likelihood for SDE fitting.** `omai-engine/stochastic` simulates SDEs (`sdeint`, (done in 0.1.14, site integrated 2026-12-06)
      `simulateDiffusion`) but has no likelihood of observed paths under an `Sde`, which every neural-SDE or parametric
      diffusion fit on dense observations needs. Sketch: `eulerMaruyamaLogLikelihood(sde: Sde, paths: TensorLike /* [P, T,
...state] */, times: TimesLike): Value` (Gaussian transitions with mean y + f dt and covariance g gᵀ dt, summed over
      steps and paths, differentiable in the parameters the coefficients close over), with an option for the exact
      Ornstein-Uhlenbeck transition as a check. Used by `neural-stochastic-and-controlled-differential-equations`
      (NeuralSdeFit.tsx via `neural-sde.stage.ts`). Stand-in for a scalar state on pooled transitions:
      `content/notes/part-6-neural-architectures/scientific-machine-learning/structured-dynamics/_shared/neural-sde.ts`
      (`eulerMaruyamaNll`).

### neuro-symbolic-learning-1 (2026-12-05)

- [x] **Differentiable weighted model count and semantic loss.** `weightedModelCount(formula: Formula | string, (done in 0.1.14, site integrated 2026-12-06)
probabilities: Readonly<Record<string, TensorLike>>): Value`, the probability that independent Bernoulli variables
      satisfy a propositional formula, elementwise over broadcast tensors and differentiable in the probabilities; and
      `semanticLoss(formula, probabilities): Value` = `-log weightedModelCount`, computed in log space. Small formulas can
      sum over `models()`; larger ones want a compiled circuit, `compileDdnnf(formula): Circuit` with `circuit.evaluate(
weights)` and `circuit.gradient(weights)` (one upward and one downward pass, Darwiche and Marquis 2002), which
      would also serve ProbLog inference. Used by `semantic-loss` (SemanticLossSurface.tsx). Stand-in:
      `content/notes/part-5-learning-paradigms/logic-and-rule-learning/neuro-symbolic-learning/_shared/semantic-loss.ts`
      (`modelCount`, a sum over the engine's `models()` with tensor products).
- [x] **Differentiable ProbLog with neural annotated disjunctions.** The engine's ProbLog (`successProbability`, (done in 0.1.14, site integrated 2026-12-06)
      `proofSets`, `learnProbabilities` by EM) works on plain numbers. DeepProbLog needs the success probability of a
      query as a traced `Value` of the fact probabilities, with annotated disjunctions `p1::h1; ...; pn::hn` (mutually
      exclusive choices, such as a digit classifier's softmax) supplied as tensors: `problogQueryProbability(program:
ProbabilisticProgram & { disjunctions?: { name: string; heads: string[] }[] }, query: string, weights: Readonly<Record<
string, Value>>): Value`, built by compiling the query's proofs to a circuit once and evaluating it on the tensors.
      Used by `deepproblog` (DigitAddition.tsx via `addition.stage.ts`), which writes the addition program's success
      probability by hand as `P(sum = s) = Σ_{i+j=s} p1_i p2_j` with a constant matrix. Stand-in:
      `content/notes/part-5-learning-paradigms/logic-and-rule-learning/neuro-symbolic-learning/deepproblog/addition.stage.ts`.

### markov-decision-processes-1 (2026-12-05)

- [x] **Tabular POMDPs.** A `Pomdp` type next to `TabularMdp` (`transitions[a][s][s']`, `observations[a][s'][o]`, (done in 0.1.14, site integrated 2026-12-06)
      `rewards[s][a]`, `gamma`); `beliefUpdate(pomdp, belief, action, observation): { predicted; posterior; evidence }`
      (predict through the transitions, correct with `bayesRule`); `pomdpValueIteration(pomdp, horizon, options?: {
epsilon?: number; prune?: 'incremental' | 'none' }): { layers: AlphaVector[][] }` with `AlphaVector = { values:
number[]; action: number }`, exact backups with incremental pruning (Cassandra, Littman and Zhang 1997; one linear
      program per candidate in general, an upper-envelope sweep for two states) and an ε-pruning tolerance, which the
      tiger problem needs at low accuracies, where near-duplicate vectors pile up; `beliefValue(alphas, belief): { value;
index }`; `pointBasedValueIteration(pomdp, beliefs, options)` (Pineau, Gordon and Thrun 2003); a
      `simulatePomdp(pomdp, policy, belief0, steps, key)` rollout returning states, beliefs, actions, observations and
      rewards; and `tigerPomdp({ accuracy, listenCost, treasure, tigerPenalty, gamma })` among the environments. Used by
      `partially-observable-markov-decision-process` (TigerBelief.tsx). Stand-in:
      `content/notes/part-5-learning-paradigms/reinforcement-learning/markov-decision-processes/_shared/pomdp.ts` (exact
      for two states only; more states fall back to pointwise-dominance pruning).
- [ ] **Modified policy iteration.** `policyEvaluationAlgorithm(mdp, policy, { init?: ArrayLike<number> })`, a warm
      start for iterative evaluation (it always starts from V = 0 now), and `modifiedPolicyIterationAlgorithm(mdp, { m:
number; policy?; init?; tol? }): Algorithm<{ V; policy; phase: 'improve' | 'evaluate'; sweeps; changed; delta }>`,
      which improves greedily (keeping the current action on ties) and then runs m warm-started expectation sweeps; m = 1
      is value iteration and m → ∞ policy iteration (Puterman and Shin 1978). Used by `generalised-policy-iteration`
      (GpiStepper.tsx). Stand-in:
      `content/notes/part-5-learning-paradigms/reinforcement-learning/markov-decision-processes/_shared/gpi.ts` (`gpiTrace`,
      which overrides `init` on the engine's `policyEvaluationAlgorithm`).

### monte-carlo-and-temporal-difference-1 (2026-12-05)

- [x] **n-step TD prediction agent.** `nStepTd(env, { n: number; alpha?: StepSize; gamma?: number; initialValue?: number; (done in 0.1.14, site integrated 2026-12-06)
policy? }): Agent<TdState, O, number>` in `omai-engine/agents` beside `td0` and `tdLambda`: keeps the last n states
      and rewards, updates V(S_t) towards the n-step return G_{t:t+n} at time t + n, and flushes the buffer with truncated
      returns at the end of an episode (bootstrapping from V on truncation only). `n: Infinity` is sequential every-visit
      constant-α Monte Carlo prediction, which the engine lacks as a fixed-policy agent (`offPolicyMonteCarloPrediction`
      with target = behaviour is first-visit sample-average and about 66 µs per blackjack episode; the offline
      `semiGradientTd` with λ = 1 sums the episode's updates and overshoots at α ≥ 0.1 when states repeat). Used by
      `n-step-bootstrapping` (NStepSweep.tsx), `eligibility-traces` and `random-walk-prediction` (WalkRace.tsx). Stand-in:
      `content/notes/part-5-learning-paradigms/reinforcement-learning/monte-carlo-and-temporal-difference/_shared/n-step-td.ts`.
- [x] **A linear-time training loop for many short episodes.** `trainingAlgorithm` copies its `returns`, `lengths` and (done in 0.1.14, site integrated 2026-12-06)
      `episodeStarts` arrays into the state at every episode, so 100 000 blackjack episodes cost time quadratic in the
      episode count. Either keep them in growable typed buffers exposed as views, or add `runAgent(env, agent, { episodes;
key; onEpisode?: (state, episode) => void; every? }): AgentState` that interleaves act, step and learn and reports
      snapshots without keeping a history. Used by `monte-carlo-prediction-and-control` (MonteCarloBlackjack.tsx) and
      `function-approximation-and-the-deadly-triad` (BairdDivergence.tsx). Stand-ins: the loops in
      `content/notes/part-5-learning-paradigms/reinforcement-learning/monte-carlo-and-temporal-difference/_shared/blackjack.ts`
      and `.../_shared/baird.ts`.
- [x] **Traces as used on the last step of an episode.** `tdLambda` resets `z` when an episode ends, so a figure that (done in 0.1.14, site integrated 2026-12-06)
      shows the traces that weighted the final TD error must rebuild them. Keep the pre-reset traces in the state (for
      example `lastTraces`) or reset at the start of the next episode instead. Used by `eligibility-traces`
      (TraceWalk.tsx). Stand-in: `usedTraces` in `.../_shared/random-walk.ts`.

### policy-methods-1 (2026-12-05)

- [ ] **The short corridor.** `shortCorridor({ gamma?: number }): TabularMdp` (or an `EnvDefinition` with `mdpFromEnv`
      support) among the environments: Sutton and Barto's Example 13.1, three cells and a goal, reward −1 per step, the left
      wall holding the agent in cell 0 and cell 1 reversing the actions, with observations that do not identify the cell, so
      that the best policy is stochastic (p(right) = 2 − √2 at γ = 1). Used by
      `trust-region-and-proximal-policy-optimisation` (CorridorSurrogate.tsx). Stand-in:
      `content/notes/part-5-learning-paradigms/reinforcement-learning/policy-methods/_shared/corridor.ts` (`corridorMdp`).
- [x] **TRPO's line search as a function.** `trpoLineSearch(theta: readonly number[], step: readonly number[], { (done in 0.1.14, site integrated 2026-12-06)
surrogate: (theta) => number; kl: (theta) => number; maxKl: number; shrink?: number; maxSteps?: number }): {
theta: number[]; fraction: number; accepted: boolean; trials: { fraction: number; kl: number; improvement: number;
accepted: boolean }[] }` in `omai-engine/agents` beside `trpoStep`: the backtracking search the `trpo` agent runs
      internally (`lineSearchShrink`, `lineSearchSteps`), exposed with its trials so a figure can show rejected steps.
      Used by `trust-region-policy-optimisation` (TrpoUpdate.tsx). Stand-in: `trpoTrace` in
      `content/notes/part-5-learning-paradigms/reinforcement-learning/policy-methods/_shared/softmax-bandit.ts`.

### model-based-and-offline-1 (2026-12-05)

- [x] **The expectile of a weighted sample.** `expectile(values: TensorLike, tau: number, options?: { weights?: TensorLike; (done in 0.1.14, site integrated 2026-12-06)
axis?: number }): number | Tensor` in `omai-engine/stats`, the minimiser of Σ w |τ − 1(x < m)| (x − m)² (Newey and
      Powell), by iteratively reweighted means or sorting; the companion of `quantile`. `expectileRegressor` fits the same
      loss with features but takes about 20 ms per fit, too slow inside an iteration. Used by `implicit-q-learning`
      (ExpectileValue.tsx, OfflineBridge.tsx). Stand-in: `sampleExpectile` in
      `content/notes/part-5-learning-paradigms/reinforcement-learning/model-based-and-offline/_shared/expectile.ts`.
- [x] **Tabular offline learners on a dataset.** `empiricalMdp(dataset: Transition<number, number>[], { nStates; (done in 0.1.14, site integrated 2026-12-06)
nActions; gamma; unseen?: 'terminate' | 'selfLoop' | { reward: number } }): TabularMdp & { counts: Float64Array }`
      (the count model of a dataset, with a stated rule for pairs the data never tried) and `tabularIql(dataset, { nStates;
nActions; gamma; tau; beta; iterations? }): { Q: Float64Array; V: Float64Array; policy: number[] }` (in-sample
      expectile backups and the advantage-weighted extraction), beside the neural `iql`, which needs thousands of steps to
      learn a 45-cell gridworld. Used by `implicit-q-learning` (OfflineBridge.tsx). Stand-ins: `collect`, `naiveOffline`
      and `tabularIql` in `.../model-based-and-offline/_shared/offline-grid.ts`.
- [x] **A turn-based environment as a search game.** `aecGame<S, A>(env: AecEnv<S, unknown, A>, options?: { key?: (s: S) (done in 0.1.14, site integrated 2026-12-06)
=> StateKey }): Game<S, A>` in `omai-engine/search` (or `rl`), so `mctsAlgorithm`, `minimax` and the other game-tree
      searches run on `ticTacToe`, `connectFour` and the other `AecEnv` games without hand-written glue (players from
      `currentAgent`, moves from `legalActions`, utilities from the terminal rewards). `gameMcts` runs MCTS on an
      `AecEnv` but is not a traced algorithm, so a figure cannot step it. Used by `monte-carlo-tree-search` (MctsWalk.tsx)
      and `alphazero-and-muzero` (PriorAndValue.tsx). Stand-in: `TIC_TAC_TOE` in `.../model-based-and-offline/_shared/tictactoe.ts`.
- [ ] **Decision transformer training speed.** `decisionTransformer` takes about 14 ms per gradient step at its default
      sizes and about 15 ms per step even at context 4, width 16 and one layer on a 25-cell gridworld (300 steps: 4.5 s),
      too slow for a figure's 2 s budget, so the decision-transformer figure uses RvS (`behaviourCloning` on the state and
      return-to-go) instead. Batched attention over the minibatch, or a fused causal-attention block, would let a small
      model train in about a second. Used by `decision-transformer` (TargetReturn.tsx).

### imitation-and-reward-learning-1 (2026-12-05)

- [x] **The learner policy of DAgger and behaviour cloning.** `daggerPolicy(state: DaggerState, env): (observation) => (done in 0.1.14, site integrated 2026-12-06)
action` in `omai-engine/agents` (or a `policy` field on the state), so a figure can run the current learner without
      rebuilding its MLP from `params`. Today the state holds the parameters only, and the network shape has to be repeated
      outside the engine. Used by `behavioural-cloning` (PendulumCloning.tsx) and `dagger` (DaggerRounds.tsx). Stand-in:
      `learnerPolicy` in `.../imitation-and-reward-learning/_shared/pendulum-imitation.ts`.
- [x] **Potential-based reward shaping as an environment wrapper.** `potentialShaping<S, O, A>(env: Env<S, O, A>, phi: (done in 0.1.14, site integrated 2026-12-06)
(observation: O) => number, options?: { gamma?: number; terminalZero?: boolean }): Env<S, O, A>` in `omai-engine/rl`,
      adding `gamma * phi(o') - phi(o)` to each reward (with `phi = 0` at terminal states), beside a `transformTransition`
      wrapper whose map sees `(o, a, o', r)`. `transformReward` sees only the reward, so shaping has to be written into
      the transition table. Used by `reward-design-and-shaping` (ShapingRace.tsx). Stand-in: `shapedEnv` and
      `shapingTerm` in `.../imitation-and-reward-learning/_shared/shaping-study.ts`.
- [ ] **Exact adversarial imitation on a tabular MDP.** `tabularAdversarialImitation(mdp: TabularMdp, expert:
TabularPolicy, options?: { step?: number; rounds?: number; reward?: 'gail' | 'airl' })` as a traced algorithm in
      `omai-engine/agents`, whose state per round holds the policy, its occupancy measure, the optimal discriminator
      `rho_E / (rho_E + rho_pi)`, its reward and the Jensen–Shannon divergence, with the policy step a mirror-descent update
      on the advantages (a reusable `mirrorDescentPolicyStep(mdp, policy, reward, eta)`). `gail` needs PPO and a network
      discriminator and is too slow and noisy to show the occupancy-matching mechanism. Used by
      `generative-adversarial-imitation-learning` (OccupancyMatching.tsx). Stand-in: `gailStudy` in
      `.../imitation-and-reward-learning/_shared/gail-study.ts`.
- [x] **Reward learning from pairwise preferences with active queries.** `preferenceRewardModel(options?: { alpha?: (done in 0.1.14, site integrated 2026-12-06)
number })` fitting a linear Bradley–Terry reward on segment feature differences (logistic regression without
      intercept), with `selectQuery(model, candidates: number[][], answered: number[][], rule: 'uncertainty' |
'information' | 'volume')` returning the index of the next pair (D-optimal score `p(1 - p) d' A^-1 d`, volume removal
      as Sadigh et al. 2017). `linearModel` fits the reward, but the query rules are general and missing. Used by
      `preference-based-reinforcement-learning` (PreferenceQueries.tsx). Stand-in: `runOnce` in
      `.../imitation-and-reward-learning/_shared/preference-study.ts`.
- [ ] **A conditional Gaussian mixture from paired samples.** `kernelConditionalMixture(pairs: { x: number[]; y:
number[] }[], x: number[], options: { bandwidth: number; neighbours?: number; std: number })` in
      `omai-engine/stochastic` returning a `GaussianMixtureTruth` of `y` given `x` (Nadaraya–Watson weights), so that an
      exact conditional denoiser can stand in for a trained diffusion policy, and its mean is the regression policy. Used
      by `diffusion-policies` (TwoWaysRound.tsx). Stand-in: `conditional` and `meanAction` in
      `.../imitation-and-reward-learning/_shared/diffusion-policy.ts`.

### statistical-relational-learning-1 (2026-12-05)

- [x] **Hinge-loss Markov random fields (probabilistic soft logic).** `hingeMrfMap(n: number, potentials: { weight: (done in 0.1.14, site integrated 2026-12-06)
number; constant: number; terms: [index: number, coefficient: number][]; squared: boolean }[], options?: {
equalities?: { terms: [number, number][]; constant: number }[]; solver?: 'interior' | 'admm' }): { y: number[];
objective: number; distances: number[] }` in `omai-engine/logic`, MAP inference over truth values in [0, 1] by an LP
      (linear hinges) or QP (squared hinges), with the consensus ADMM of Bach et al. 2017 for large groundings; plus
      `groundSoftLogic(rules, constants, evidence)` turning weighted Łukasiewicz rules into those potentials, and
      `learnSoftLogicWeights` (MAP-approximated likelihood gradient). Used by `probabilistic-soft-logic` (SoftLogicMap.tsx).
      Stand-in: `hingeMrfMap` in
      `content/notes/part-5-learning-paradigms/logic-and-rule-learning/statistical-relational-learning/_shared/soft-logic.ts`
      (linprog/quadprog with one slack per potential; rules grounded by hand).
- [ ] **Aggregate parents in plate models (probabilistic relational models).** `groundPlateModel` projects plate
      indices, so a node cannot depend on a variable-sized set of parents reached through a relation (a student's ranking on
      the mean of all of the student's grades). Wanted: a parent spec `{ node: 'grade', via: 'registration', aggregate: 'mean'
| 'mode' | 'count' | 'max' | 'noisyOr' }` grounding to a deterministic aggregate node with the CPT over its value, and
      `fitPlateModel` pooling counts across objects for it. Used by `probabilistic-relational-models` (StudentsCourses.tsx
      uses only single-valued slot chains, which plates cover; the note describes aggregates in prose). Stand-in: none.

### multi-agent-1 (2026-12-05)

- [ ] **Policy-space response oracles (double oracle).** `psro(game: NormalFormGame, options?: { iterations?: number;
metaSolver?: 'nash' | 'uniform' | 'latest' | ((payoffs: number[][]) => number[]); initial?: number[]; oracle?:
(game, opponentMixture: number[]) => number }): Algorithm<{ population: number[]; meta: number[][]; mixture:
number[] }>`, as a `games` learning algorithm beside `fictitiousPlayAlgorithm`: each step solves the restricted
      meta-game for a mixture over the population (`solveZeroSum` for 'nash' in zero-sum games) and adds the oracle's best
      response to it; an extensive-form or RL oracle can be passed in. Used by `self-play-and-population-based-training`
      (SelfPlaySimplex.tsx). Stand-in: `content/notes/part-5-learning-paradigms/reinforcement-learning/multi-agent/_shared/self-play.ts`
      (`psroTrace`, normal-form only).
- [ ] **Stateless matrix-game environment.** `matrixGame.create({ payoffs, rounds, observation: 'none' })`, so a
      repeated matrix game gives every agent one constant observation (`discrete(1)`) and tabular learners keep one row of
      Q-values. Used by `markov-games` (IndependentLearners.tsx). Stand-in: `statelessMatrixGame` in
      `content/notes/part-5-learning-paradigms/reinforcement-learning/multi-agent/_shared/matrix-learners.ts`.
- [ ] **Isotonic regression on a product of orders.** `isotonicRegression2d(values: number[][], options?: { weights?:
number[][]; rowOrder?: number[] | 'search'; columnOrder?: number[] | 'search' }): { fit: number[][]; rowOrder:
number[]; columnOrder: number[]; error: number }`, the weighted least-squares table that is non-decreasing along given
      (or searched) orderings of the rows and columns; the 1-d case is the pool-adjacent-violators algorithm. It is what a
      monotonic (QMIX) mixing of per-agent utilities can represent on one state. Used by
      `value-decomposition-for-cooperative-agents` (MonotonicFit.tsx). Stand-in: `monotonicFit` in
      `content/notes/part-5-learning-paradigms/reinforcement-learning/multi-agent/_shared/value-decomposition.ts` (one
      engine `quadprog` per pair of orderings).

### value-based-methods-1 (2026-12-05)

- [ ] **Maximisation-bias MDP.** `maximisationBias({ branches?: number; mean?: number; sd?: number })`, an `Env` with
      state A (actions right, which ends with reward 0, and left, which moves to B) and state B (`branches` actions, each
      ending with reward N(mean, sd), default N(-0.1, 1)), as in Sutton and Barto, Example 6.7. The engine envs have one
      action set for all states, so it also needs per-state legal actions, `env.actions(state): number[]`, honoured by
      `epsilonGreedy` and the tabular agents. Used by `expected-sarsa-and-double-q-learning` (MaximisationBias.tsx).
      Stand-in: `content/notes/part-5-learning-paradigms/reinforcement-learning/value-based-methods/_shared/maximisation-bias.ts`
      and `maximisation-bias.stage.ts`, which run their own act/learn loop.
- [ ] **Random tie-breaking in `epsilonGreedy`.** `epsilonGreedy(q, epsilon, key, { ties: 'first' | 'random' })`. The
      first-maximiser rule biases every tabular agent towards action 0 while its values are tied at their initial value,
      which distorts the left-share curve of the maximisation-bias example. Stand-in: `epsilonGreedyAmong` in
      `_shared/maximisation-bias.ts`.
- [ ] **Tabular distributional policy evaluation.** `quantileTd({ levels: number[] | number; alpha })` and
      `categoricalTd({ atoms: number; vMin; vMax; alpha })`, agents (or `learn` steps over a `TabularState`) that hold
      per-pair quantile locations or atom probabilities and update them from transitions, bootstrapping from the next
      pair's representation (quantile TD: theta_i += alpha (tau_i - share of targets below theta_i); categorical TD: mix
      towards `categoricalProjection`). Returns the per-pair representation and a `returnDistribution(state, action)`
      reader with mean, CDF and quantile. Useful also: `wasserstein1(a, b)` on discrete distributions and
      `exactReturnDistribution(env, policy)` for small acyclic MDPs. Used by `distributional-reinforcement-learning`
      (ReturnDistribution.tsx). Stand-in: `value-based-methods/_shared/return-distribution.ts`.
- [ ] **Overestimation study helper (low priority).** The van Hasselt et al. (2016) figure 2 replica fits a polynomial
      per action to a few sampled states and compares the max of the fits with the double estimate; it is composed from
      `polyfit`/`polyval` and needs nothing new beyond an optional `polyfit` scaling of x to [-1, 1] for high degrees.
      Stand-in: `value-based-methods/_shared/overestimation.ts`.

### policy-methods-2 (2026-12-06)

- [ ] **Constrained MDPs by linear programming.** `solveConstrainedMdp(mdp: TabularMdp, costs: readonly TabularMdp[] |
readonly number[][][], limits: readonly number[]): { feasible: boolean; policy: number[][]; reward: number; costs:
number[]; multipliers: number[]; occupancy: number[][] }` in `omai-engine/rl` beside `occupancyMeasure`: maximise the
      discounted reward over the discounted state-action occupancy subject to the flow equations, x ≥ 0 and one row per
      cost limit (Altman 1999), returning the randomised optimal policy x(s, a) / Σ x(s, ·), the costs it spends and the
      dual of each cost row (the optimal Lagrange multipliers). Terminal outcomes must leave the flow as `TabularMdp`
      treats them. Used by `constrained-reinforcement-learning` (PrimalDualGrid.tsx). Stand-in: `constrainedOptimum` in
      `content/notes/part-5-learning-paradigms/reinforcement-learning/policy-methods/_shared/hazard-grid.ts` (one constraint,
      engine `linprog`).
- [ ] **Primal-dual policy optimisation on a tabular CMDP.** `primalDualPolicyGradientAlgorithm(mdp: TabularMdp, cost:
TabularMdp, { limit: number; policyRate: number; dualRate: number; update?: 'natural' | 'projected'; lambda0?: number
}): Algorithm<{ policy: number[][]; lambda: number; reward: number; cost: number; averageReward: number; averageCost:
number }>`: exact evaluation of reward and cost, a natural-gradient (multiplicative weights) or projected-gradient step
      on the softmax policy for r − λc, and the projected dual step λ ← max(0, λ + η_λ (J_c − d)) (Ding et al. 2020), with
      running averages of the iterates; optionally PID control of λ as `lagrangianPpo` already offers (Stooke et al. 2020).
      The tabular counterpart of `lagrangianPpo`, whose state cannot be inspected per iteration with exact values. Used by
      `constrained-reinforcement-learning` (PrimalDualGrid.tsx). Stand-in: `primalDualTrace` in
      `.../policy-methods/_shared/hazard-grid.ts`.
- [ ] **Learning curves from episodes.** `episodeCurve(endSteps: readonly number[], returns: readonly number[], {
steps: number; bins: number; fill?: 'previous' | 'nan' }): { x: number[]; values: number[] }` in `omai-engine/rl`
      beside `aggregateCurves`: the mean return of the episodes that ended in each of equal bins of environment steps (an
      empty bin repeats the previous value), so that runs with episodes ending at different steps share one grid before
      aggregation (`alignCurves` interpolates between episode ends instead, which draws a straight line through a gap). Used
      by `policy-gradient-methods-on-cart-pole` (CartPoleComparison.tsx) and `continuous-control-on-a-pendulum`
      (ContinuousControl.tsx). Stand-in: `binnedReturns` and `meanCurve` in
      `.../policy-methods/_shared/learning-curves.ts`.
- [ ] **Speed of the off-policy actor-critics.** `ddpg`, `td3` and `sac` with two hidden layers of 32 units train
      Pendulum-v1 at about 570, 500 and 315 steps per second in node (6,000 steps: 10.6 s, 12.1 s, 19.2 s), so the pendulum
      comparison trains only on demand, at about 40 s for one seed. Batching the actor and critic updates of one gradient
      step into fewer tensor operations, or a typed-array fast path for small MLPs, would let the figure train on load. Used
      by `continuous-control-on-a-pendulum` (ContinuousControl.tsx via `pendulum-runs.stage.ts`).

### Triage for omai 0.1.14 (2026-12-05, answer to the whitebox-js session)

Bugs and speed, status on the site today (repros: `.scratch/omai-migration/repro.mjs`, `repro2.mjs`, run with node from the repo root):

- B-9 not blocking: the Fokker–Planck figure uses constant σ only. Repro: `fokkerPlanck({ drift: () => 0, sigma: (x) => x }, N(1, 0.05²) pdf, [0.01, 4], 400, { dt: 0.001, tEnd: 0.5, theta: 0.5, every: 500 })` gives mean 1.519 at t = 0.5 (should be 1; mass 1.000). The same call with OU (drift −x, σ = 1, start 2) gives 1.21319 against exact 1.21306.
- B-10 cosmetic: ActivationExplorer plots `grad((v) => sum(elu(v)))(x)` with `elu` from `omai-engine/nn` on a tensor; at x = 0 it returns 0.5 (also `elu(v, 1)`). Grid −1..1 in 5 gives [0.368, 0.607, 0.5, 1, 1].
- B-11 cosmetic, visible: BitsErrorExplorer's "clipped fraction" readout is non-zero for affine. Repro: W = 64×64 standard normals, `quantParams(W, { bits: 4, symmetric: false })` → clipped 0.073%; with `axis: 0` → 1.86%; symmetric → 0 both ways. Should be 0 when the range is the data's min and max.
- B-12 workaround in place (`fromStorage` in 81 files).
- B-13 workaround in place (argument clamped at 30 in generalised-additive-models/_shared/gamlss-growth.stage.ts).
- B-14 workaround in place (same file starts the cycles from the family's starting values). Repro: that stage's growth chart with `gamlssExtended('studentT')` on another key; no smaller repro yet.
- P-9 to P-13 not blocking: hand-written loops or the stage worker stand in. P-12 makes a drag lag about 84 ms and P-13 makes the grokking run take about 40 s.
- P-14 workaround in place (the fit runs in the worker, 2.2 to 3.5 s).

Build-out requests (D1: figure code stays in the site, the engine gets reusable pieces):

- Engine:
  - Losses and samplers: patchMask, selfDistillationLoss, maskTokens, spanMask, reciprocalRankFusion, matryoshkaLoss, the infoNce extraNegatives option, SigLIP, dgiLoss.
  - Geometry: circularHarmonicBasis, sphericalHarmonics, PCA frames and frame averaging, Poincaré operations, Riemannian optimisers (NF-12).
  - Metrics: disentanglementMetrics, intrinsicDimension, purity, CCA, Procrustes, anisotropy, the prequential probe codelength.
  - Graph and knowledge-graph methods: NetMF walkMatrix, node2vec, TransH and the other knowledge-graph models, sarkarEmbedding, poincareEmbedding.
  - Logic: weightedModelCount and the semantic loss, differentiable ProbLog, hingeMrfMap, aggregate parents in plate models.
  - Reinforcement learning: Pomdp, a warm start for policy evaluation, nStepTd, tdLambda traces on the last step, trpoLineSearch, expectile, empiricalMdp and the tabular offline learners, the aecGame adapter, the daggerPolicy accessor, the potentialShaping wrapper, preferenceRewardModel.
  - Dynamics: the Euler–Maruyama transition likelihood.
  - Bug-like: kMeans hyperSpace capped at 20.
  - Speed: LagrangianNet batching, the linear-time trainingAlgorithm, decisionTransformer training, the multinomial probe.
- Site, stays composed: latentFactors, twoViews, oscillatorRegimes, formantSpeech, shortCorridor, tabularAdversarialImitation, kernelConditionalMixture, the representationProbe route adapter. Each is a one-figure dataset or study; promote one if a second note needs it.

Most wanted moves out of _shared/:

1. The linear-time training loop and nStepTd: reinforcement-learning/monte-carlo-and-temporal-difference/_shared/n-step-td.ts, plus the loops in blackjack.ts and baird.ts. Every RL figure with many short episodes slows quadratically today.
2. The Box–Cox Cole–Green family with the start fix (LT-1, B-13, B-14): generalised-additive-models/_shared/distributional-families.ts and gamlss-growth.stage.ts.
3. expectile with the tabular offline learners: reinforcement-learning/model-based-and-offline/_shared/expectile.ts and offline-grid.ts.

### hierarchical-and-goal-conditioned-1 (2026-12-06)

- [ ] **Successor representation of a tabular policy.** `successorMatrix(mdp: TabularMdp, policy: number[][], gamma:
number): number[][]` in `omai-engine/rl` beside `occupancyMeasure`: M = (I − γ P_π)^{-1} with P_π the policy's
      state-transition matrix, rows summing to 1/(1 − γ); terminal states should either absorb or be optional
      (`{ terminal: 'absorb' | 'restart' | 'ignore' }`), because the four-rooms model's absorbing goal makes the TD and
      exact matrices disagree. With it, `successorFeatures(mdp, policy, gamma, phi: number[][]): number[][]` = M Φ and
      `gpi(psis: number[][][], w: number[]): number[]` (greedy action per state over max_i ψ_i(s, a)ᵀ w). Used by
      `successor-representation` (SuccessorRooms.tsx). Stand-in: `successorMatrix` and `randomWalkMatrix` in
      `content/notes/part-5-learning-paradigms/reinforcement-learning/hierarchical-and-goal-conditioned/_shared/successor.ts` (engine `inv`).
- [ ] **TD learning of the successor representation.** `successorTd({ n, gamma, alpha }): Agent`-style learner, or a
      function `successorTd(transitions: Iterable<[number, number]>, n, { gamma, alpha }): number[][]`, applying
      M(s, ·) ← M(s, ·) + α (e_s + γ M(s', ·) − M(s, ·)) per transition; an action-conditioned option M(s, a, ·) and a
      successor-feature variant with a feature map. Used by `successor-representation`. Stand-in: `successorTd` in
      `content/notes/part-5-learning-paradigms/reinforcement-learning/hierarchical-and-goal-conditioned/_shared/successor.ts`.
- [ ] **Bit-flipping environment.** `makeBitFlipping({ n, maxSteps?: n }): Env<{ bits: number[]; goal: number[] },
number[], number>` in `omai-engine/environments`: observation = bits then goal (the default goal layout of
      `relabelEpisode`), action flips one bit, reward −1 per step and 0 on the step that matches (episode ends), goal drawn
      at reset and never equal to the start. The canonical HER benchmark (Andrychowicz et al. 2017). Used by
      `goal-conditioned-reinforcement-learning` (HindsightBitFlip.tsx). Stand-in: `bitFlipping` and `bitFeatures` in
      `content/notes/part-5-learning-paradigms/reinforcement-learning/hierarchical-and-goal-conditioned/_shared/bit-flip.ts`.
- [ ] **Two-level subgoal agent.** `twoLevelAgent({ subgoals: number[]; horizon: number; low: 'model' | 'learnt';
model?: TabularMdp; gamma; alpha; epsilon; lowAlpha?; relabel?: 'all-goals' | 'none' }): Agent<number, number> &
{ rollout(env, start): { path: number[]; chosen: number[] } }` in `omai-engine/agents`: SMDP Q-learning over
      subgoals at the top; a low level that is either `subgoalOption` per subgoal or a goal-conditioned Q-table learnt from
      −1 per step with all-goals updates; a subgoal ends after `horizon` steps or on arrival. Needs a k-step time-limited
      option (`timeLimitedOption(option, k)`), which `subgoalOption` lacks. Used by `hierarchical-reinforcement-learning`
      (TwoLevelMaze.tsx). Stand-in: `trainTwoLevel`, `pretrainedSkills` and `mazeEnv` in `content/notes/part-5-learning-paradigms/reinforcement-learning/hierarchical-and-goal-conditioned/_shared/two-level.ts`
      (about 1 s per study for 3 runs × 3 learners × 150 episodes).
- [ ] **Hallway options with a goal inside a room (behaviour note, not a bug).** `hallwayOptions(makeFourRooms({ goal
}))` solves each option on the model in which the goal absorbs, so with the goal at (3, 9) the two options of that
      room never step onto it and route around it. That is right for "reach the hallway" but surprises a reader who expects
      the option to pass through; document it, or offer `{ goal: 'absorb' | 'pass' }`. Seen in
      `content/notes/part-5-learning-paradigms/reinforcement-learning/hierarchical-and-goal-conditioned/_shared/options-study.ts`.

### exploration-1 (2026-12-06)

- [ ] **Finite-horizon planning on a tabular MDP.** `finiteHorizonValueIteration(mdp: TabularMdp, horizon: number,
{ cap?: number }): { policy: number[][]; values: number[][] }` in `omai-engine/rl` beside `valueIteration`:
      backward induction from V_H = 0 with γ = 1, a step-dependent greedy policy `policy[h][s]`, and an optional cap
      V_h ≤ cap (H − h) for optimistic models. With it, `evaluateNonStationaryPolicy(mdp, policy: number[][]): number[]`
      (the H-step value of a step-dependent policy). Episodic exploration needs both, and `valueIteration` is discounted
      and stationary. Used by `optimistic-exploration-in-markov-decision-processes` and
      `posterior-sampling-for-reinforcement-learning`. Stand-in: `planFiniteHorizon` and `evaluatePlan` in
      `content/notes/part-5-learning-paradigms/reinforcement-learning/exploration/_shared/episodic-agents.ts` (engine `qFromV`).
- [ ] **R-max and UCB-VI agents.** `rmaxAgent(env, { horizon, visitThreshold, rMax })` and `ucbviAgent(env, {
horizon, bonusScale, rMax, bonus?: 'hoeffding' | 'bernstein' })` in `omai-engine/agents`, episodic tabular agents
      over the `Agent` contract: counts N(s, a), N(s, a, s') and reward sums; at each episode start build the R-max model
      (unknown pairs absorb in a state paying rMax) or the empirical model with reward bonus c H rMax / √N (unvisited pairs
      worth the cap), plan by finite-horizon backward induction, follow `policy[h]` until the episode ends. The spec's
      `rmaxAgent` (one discounted agent) is less useful than the episodic pair. Used by
      `optimistic-exploration-in-markov-decision-processes` (OptimisticChain.tsx) and
      `posterior-sampling-for-reinforcement-learning` (PosteriorChain.tsx). Stand-in: `rmaxAgent`, `ucbviAgent`,
      `rmaxModel`, `ucbviModel` in `content/notes/part-5-learning-paradigms/reinforcement-learning/exploration/_shared/episodic-agents.ts` (about 0.1 s per 200 episodes of RiverSwim).
- [ ] **PSRL agent and posterior MDP sampler.** `psrlAgent(env, { horizon, transitionPrior: number, rewardPrior: {
mean, sd }, noiseSd })` in `omai-engine/agents`, and `samplePosteriorMdp(counts, key, { prior, sigma }):
TabularMdp` in `omai-engine/rl`: P(· | s, a) ~ Dirichlet(α0 + N(s, a, ·)) (engine `dirichlet`), r(s, a) ~
      N(ΣR / (N + 1), σ² / (N + 1)), one sample per episode, solved by finite-horizon backward induction. A count-table type
      for tabular models (`TransitionCounts` with `addTransition`, `empiricalMdp(counts, { unvisited: 'self-loop' |
'uniform' })`) would serve R-max, UCB-VI, PSRL and Dyna alike. Used by `posterior-sampling-for-reinforcement-learning`.
      Stand-in: `psrlAgent`, `psrlSample`, `emptyCounts`, `addTransition` in `content/notes/part-5-learning-paradigms/reinforcement-learning/exploration/_shared/episodic-agents.ts`.
- [ ] **Count bonus on zero-initialised Q-learning (behaviour note).** `intrinsicReward(qLearning(env),
countBonusModule(env))` with the default `initialValue: 0` repeats tried actions: the first bonus makes Q(s, a1) > 0
      while untried actions stay at 0, so the greedy choice keeps a1 (on a 12 × 8 open grid it saw 78% of cells and never
      found the goal in 150 episodes). Starting the inner table at scale · β / (1 − γ) fixes it. Document it on
      `countBonusModule`, or give `intrinsicReward` an `optimisticInit: true` option that sets the inner tabular
      agent's initial value. Seen in `content/notes/part-5-learning-paradigms/reinforcement-learning/exploration/_shared/grid-study.ts`.

### model-based-and-offline-2

- [ ] **Sequential off-policy evaluation estimators.** `perDecisionIs(trajectories, targetPolicy, { gamma })`,
      `weightedPerDecisionIs(...)` and `sequentialDoublyRobust(trajectories, targetPolicy, qHat, { gamma })` in
      `omai-engine/rl`, over logged trajectories `{ states, actions, rewards, propensities }[]`, returning `{ value,
perStep }`. The bandit `ips`, `snips` and `doublyRobust` exist; the sequential forms need the cumulative ratio
      ρ_{0:t} per step, and DR needs V̂(S_t) under the target policy. Used by `off-policy-evaluation-in-reinforcement-learning`.
      Stand-in: `content/notes/part-5-learning-paradigms/reinforcement-learning/model-based-and-offline/_shared/ope-horizon.stage.ts`
      (bandit estimators applied per step, with the action history as one action and FQE from `tabularFqe`).
- [ ] **ControlModel from learned networks.** `controlModelFromNetworks(nets, params, { base: ControlModel, encode,
predictDelta: true, aggregate: 'mean' | 'sample' })` (or `ensembleDynamics`) in `omai-engine/agents`, so that
      `mpcAgent` can plan in an ensemble of fitted MLPs. Optionally `fitDynamicsEnsemble(transitions, { members, hidden,
steps, key })` to train it. Used by `model-predictive-control-with-learned-models`. Stand-in: `learnedModel` and the
      fitting loop in `content/notes/part-5-learning-paradigms/reinforcement-learning/model-based-and-offline/_shared/learned-mpc.stage.ts`.
- [ ] **`pets` agent speed.** `pets` on `pendulumModel()` took about 56 ms per control step with small settings and did not
      swing the pendulum up with 200 gradient steps, too slow for an in-browser figure of 100 steps. A batched
      particle rollout (one model call per planning step for all candidates and particles) would make it usable.

### explanation-by-rules-1

- [ ] **Rule list from a tree ensemble (inTrees).** `ensembleRuleList(trees: FittedTree[], data, { target, maxDepth,
decay, minFrequency?, minCoverage?, maxRules? }): { model: RuleModel, rules: { literals, label, captured, error }[],
pool }` in `omai-engine/explain` (or `omai-engine/rules`): harvest the condition of every node down to `maxDepth`
      (`nodeRegions` read as `Literal`s), measure each against a target (labels or the ensemble's predictions: frequency,
      majority class, error), prune each by leave-one-out with the relative decay (E₋ᵢ − E₀) / max(E₀, 1e-6) < decay
      (last literal first), de-duplicate, and summarise into an ordered `RuleModel` of kind `list` by inTrees' STEL
      (smallest error on the rows left, ties to larger cover then shorter rule; stop when the default is as good). Deng
      2019, doi:10.1007/s41060-018-0144-8. Used by `rule-extraction-from-tree-ensembles` (ForestRuleList.tsx). Stand-in:
      `harvestConditions`, `measureCondition`, `pruneCondition`, `summariseConditions` in
      `content/notes/part-5-learning-paradigms/logic-and-rule-learning/explanation-by-rules/_shared/ensemble-rules.ts`
      (about 0.6 s for 100 trees of depth 5 on 300 rows, 13 thresholds). Node harvest (non-negative QP weights over
      nodes) and SIRUS (quantile splits, frequent paths) would sit beside it.
- [ ] **TREPAN query-based tree extraction.** `trepan(predict, training, { inputModel: 'marginals' | 'joint', sMin,
maxInternalNodes, epsilon, delta, splits: 'binary' | 'm-of-n', key }): TreeModel` in `omai-engine/explain`: a
      best-first tree whose node priority is reach · (1 − fidelity), that tops up each node to `sMin` examples with
      queries drawn from the input model under the node's path constraints (per-feature `gaussianKde` or frequencies,
      rejection or truncated sampling), labels them with `predict`, and stops on the (ε, δ) purity test or the size limit.
      Craven and Shavlik 1995 (NIPS 8). Used by `rule-extraction-from-neural-networks` (QueryExtraction.tsx). Stand-in:
      `drawQueries` in `.../explanation-by-rules/_shared/query-surrogate.ts` draws one global pool of queries and the
      stage grows a plain CART tree (`decisionTreeClassifier`) on training rows plus queries, without node-wise sampling.
- [ ] **Decompositional subset rules (optional).** `subsetRules(weights, bias, { maxLiterals, negations })` returning
      the minimal literal sets that guarantee a threshold unit fires (worst case of free inputs min(0, wⱼ) for binary
      inputs), as `Literal[][]`, plus a `substituteRules` to compose layers. Fu 1994. The note
      `rule-extraction-from-neural-networks` works it by hand only; no stand-in.
- [ ] **`leafRules(FittedTree)` as boxes.** A helper returning each leaf's `{ lower, upper, label, cover }` (from
      `nodeRegions` + `isLeaf` + the leaf's class counts) and a box-to-`Literal[]` converter would remove
      `leafBoxes`, `boxLiterals` and `literalsBox` from `.../explanation-by-rules/_shared/rule-boxes.ts`.

### interpreting-transformers-1

Figures of `superposition-and-polysemanticity`, `sparse-autoencoders-for-interpretability`,
`induction-heads-and-circuits`, `activation-patching`, `activation-steering` and `attention-head-analysis`.

- [ ] **Per-head readouts from `residualModel`.** `run(tokens, hook)` returns the stream and the head outputs but not
      the attention weights. Proposed: `headReadouts(model, tokens, { hook }): { weights: Tensor /* [layer, head, query,
key] */, valueNorms: Tensor /* [layer, head, key]: |v_j W_O^h| */ }` in `omai-engine/explain`, computed inside the
      forward pass (same normalisation, rotary angles and mask) so that hooks upstream are respected. Used by
      InductionCircuit.tsx and HeadPatterns.tsx. Stand-in: `headReadouts` in `content/notes/part-6-neural-architectures/transformers/interpreting-transformers/_shared/circuits.ts`, which re-derives the
      weights from `run(...).residual` with `linear`, `splitHeads`, `rotaryAngles`, `applyRotary` and `attention` and
      assumes a pre-norm `TransformerLM` without grouped key and value heads.
- [ ] **Planted induction circuit.** `plantedInductionCircuit({ vocab, dim, ropeBase, scores }): { model, truth }` in
      `omai-engine/explain`, beside `plantedCopyCircuit`: a two-layer `TransformerLM` with a previous-token head (rotary
      positions only) and an induction head (K-composition through a previous-token subspace), a beginning-of-sequence
      sink and zero feed-forward layers, with the truth naming both heads. Used by InductionCircuit.tsx, PatchingMap.tsx
      and SteeringSweep.tsx. Stand-in: `plantedInduction` in `content/notes/part-6-neural-architectures/transformers/interpreting-transformers/_shared/circuits.ts` (32-dimensional stream, two heads of 16,
      rotary base 1e6).
- [ ] **Toy model of superposition.** `superpositionToy({ features, hidden, sparsity, importance, steps, learningRate,
restarts, key }): { weights, bias, loss, dimensionality }` in `omai-engine/explain` (Elhage et al. 2022:
      ReLU(WᵀWx + b) with importance-weighted squared error, best of several restarts), using the existing
      `toySuperposition` generator for the data. Used by SuperpositionToy.tsx. Stand-in: `superpositionRun` in
      `content/notes/part-6-neural-architectures/transformers/interpreting-transformers/_shared/superposition.ts` (a `Sequential` of two `Linear` layers with the first layer's transpose read off by hand in
      the objective; about 0.3 s per restart of 1000 full-batch steps on 512 rows).
- [ ] **Steering vectors.** `steeringVector(model, positives, negatives, { site, position }): Tensor` (difference of
      means of the stream at a site) and `steer(vector, { site, scale, positions }): SiteHook` (an additive hook) in
      `omai-engine/explain`, plus `ablateDirection(direction, { sites })` for directional ablation. Used by
      SteeringSweep.tsx. Stand-in: `steeringStudy` in `content/notes/part-6-neural-architectures/transformers/interpreting-transformers/_shared/steering.ts`.
- [ ] **Top-k SAE speed.** `saeAlgorithm` with `sparsity: 'topk'` takes about 2.5 times as long as with `'l1'` on the
      same data (1.3 s against 0.5 s for 500 steps, batch 128, 24 latents, 8 dimensions). A top-k that selects by a
      threshold per row instead of a full sort would close the gap.
- [ ] **`TransformerLM` training: NaN and speed.** Training a two-layer, two-head `TransformerLM` (vocabulary 8,
      width 16, hidden 4, untied) on repeated random sequences of length 12 with `fit`, Adam at learning rate 0.03 and
      batch 8 turns the loss to NaN at around step 450 to 500, also with `clipNorm: 1`; batch 16 trains. One step costs
      about 10 ms at width 16, length 12, batch 16, so the 300 or more steps an induction head needs take 3 to 4 s, too slow
      to retrain on a drag. The induction figures use the planted model above instead. Repro: sequences of 6 random
      tokens repeated once, the settings above.

### models-and-decoding-1

- **`passAtK(n, c, k)` and `passAtKExact(p, k)`** (already sketched as SP-1). language-model-evaluation needs them
  for its pass@k figure. Stand-in: `content/notes/part-6-neural-architectures/large-language-models/models-and-decoding/_shared/pass-at-k.ts`
  (`passAtK` as a product, the plug-in estimate, and `estimatorMoments(n, p, k)`: mean and sd of the unbiased,
  plug-in and direct estimators over a binomial count, summed with `binomial(n, p).prob`). A vectorised
  `passAtK(n, c, ks: number[])` in `omai-engine/metrics` would serve both.
- **`ngramLanguageModel(model: NgramModel, options?: { vocabulary?: string[] }): LanguageModel`** in
  `omai-engine/nn` (or `omai-engine/text`): wrap a fitted `ngramModel` as a `LanguageModel` (tokenizer from its
  vocabulary, end token in the vocabulary and used as BOS, `logits` and `step` from `distribution(context)` with the
  context padded by `bos`). Then `generate`, `beamSearchAlgorithm` and `automatonConstraint` run on any n-gram
  model. Stand-ins: `dateModel(order)` in `models-and-decoding/_shared/date-language-model.ts` and
  `characterModel(order)` in `models-and-decoding/_shared/character-language-model.ts` (the
  `characterNgramLanguageModel` gap above is the character case of this).
- **`sequenceLogProbs(lm, tokens): { logprobs: number[] }`** in `omai-engine/nn`: the per-position log-probability
  of each next token from one `logits` call (teacher-forced scoring). Stand-in: `nextCharacterLosses` in
  `models-and-decoding/_shared/character-language-model.ts`.

### working-with-llms-1 (2026-12-06)

Figures of `retrieval-pipelines-for-language-models`, `effective-context-length`, `in-context-learning` and
`prompting`.

- [ ] **Fixed-length chunking with overlap.** `chunkSpans(length: number, options: { size: number; overlap?: number }):
[start: number, end: number][]` in `omai-engine/text`: half-open token windows of `size` starting every
      `size - overlap` tokens, the last window ending at the document's end (one window for a document no longer than
      `size`), and `chunkTokens(tokens, options)` returning the token slices beside it. Any span of at most
      `overlap + 1` tokens then lies inside one window. Used by RetrievalRecall.tsx. Stand-in: `chunkTokens` in
      `content/notes/part-6-neural-architectures/large-language-models/working-with-llms/_shared/retrieval-study.ts`.
- [ ] **Reciprocal rank fusion: items a retriever did not return.** Second user of the sketch in
      text-and-sequence-representations-1 above. A lexical retriever returns only items that share a term with the query,
      so `reciprocalRankFusion` should take a score of `-Infinity` (or `NaN`) as "not returned": such an item gets no
      contribution from that ranking, rather than the rank its tie position gives it. Used by RetrievalRecall.tsx. Stand-in:
      `reciprocalRankFusion` (over rankings) and `retrievedOf` in the same `_shared/retrieval-study.ts`; both
      stand-ins (this one and the text-and-sequence-representations one) go when the engine function lands.

### reasoning-and-test-time-compute-1 (2026-12-06)

Figures of `test-time-compute-scaling`, `best-of-n-and-majority-voting`, `chain-of-thought`,
`process-reward-models`, `search-over-reasoning-steps`, `self-refinement-and-self-correction` and
`training-reasoning-models`.

- [ ] **Plurality-vote accuracy.** `majorityVoteAccuracy(k: number, p: number, m: number): number` in
      `omai-engine/stats` (or `metrics`): the probability that the correct answer, drawn with probability `p`, wins a
      plurality vote of `k` samples against `m` equally likely wrong answers, ties broken at random; with
      `majorityVoteLimit(p, m)` (1, the tie share or 0 as `p` is above, at or below `(1 - p) / m`). It must be stable to
      `k` in the hundreds (factorials overflow; a Poissonised convolution with `binomial(k, p).prob` and `lgamma`
      works). Used by TestTimeScaling.tsx, BestOfNVersusVoting.tsx and SelfConsistency.tsx. Stand-in:
      `content/notes/part-6-neural-architectures/large-language-models/reasoning-and-test-time-compute/_shared/test-time-curves.ts`.
- [ ] **Selection by an imperfect verifier.** `verifierSelectionAccuracy(n, p, tpr, fpr)` and
      `verifierCeiling(p, tpr, fpr)` beside it: the accuracy of returning a random accepted sample among `n` (a random
      sample when none is accepted), and its limit, the verifier's precision `p·tpr / (p·tpr + (1 − p)·fpr)`. Used by
      TestTimeScaling.tsx. Stand-in: the same `test-time-curves.ts`.
- [ ] **`bestOfNCurve` and `passAtKExact`** (SP-1): second user. BestOfNVersusVoting.tsx needs best-of-N accuracy
      and the mean score of the pick for a two-Gaussian score model (correct `N(d, 1)`, wrong `N(0, s²)`), by
      quadrature of `n ∫ f(x) F(x)^(n−1)`. Stand-in: `bestOfNCurve`, `scoreDensities` and `coverage` in
      `test-time-curves.ts`.
- [ ] **Generic step-level beam search.** `beamSearch<S>(root: S, options: { expand: (s: S, k: number, key) => S[];
score: (s: S) => number; done: (s: S) => boolean; width: number; branching: number; depth: number; record?: boolean
}): { best: S; frontier: S[]; tree?: { state: S; parent: number; kept: boolean }[] }` in `omai-engine/search`.
      `beamSearchAlgorithm` is token-level on a `LanguageModel`, and `mcts` is for games; a search over abstract
      states with a user scorer would serve reasoning-step search and its recorded tree. Used by SearchCompute.tsx (via
      the stage). Stand-in: `beamSearch` and `searchStudy` in `content/notes/part-6-neural-architectures/large-language-models/reasoning-and-test-time-compute/_shared/reasoning-search.ts`.
- [ ] **Monte Carlo step values.** `rolloutValues(success: number[], n: number, key)`, or a small
      `monteCarloValue` helper in `omai-engine/stats` returning the binomial estimate, its standard error and the
      any-success indicator per prefix. Minor; used by StepValues.tsx. Stand-in: `stepValues` in `reasoning-search.ts`.
- [ ] **`grpoAlgorithm`** (TR-6): second user. LengthGrowth.tsx trains a softmax policy over thinking lengths with
      group-standardised advantages and one on-policy Adam step per batch. Stand-in: `lengthTraining` in
      `content/notes/part-6-neural-architectures/large-language-models/reasoning-and-test-time-compute/_shared/reasoning-training.ts` (run in `reasoning-training.stage.ts`).
- [ ] **Two-state revision chain.** No gap: `refinementAccuracy` in `test-time-curves.ts` is figure-specific.

### diffusion-models-1 (2026-12-06)

- [ ] **Dynamic thresholding in the diffusion samplers.** `diffusionSampler` and `sampleDiffusion` take `clipX0: [lo, hi]`
      (static clipping) only. Wanted: `clipX0: { kind: 'dynamic', percentile: number, floor?: number }` (Imagen: s = max(1,
      quantile(|x̂0|, percentile)) per sample, clip to [−s, s], divide by s), or a wrapper
      `dynamicThresholding(model, schedule, { percentile }): DiffusionModel` in `omai-engine/stochastic` that returns the
      ε implied by the thresholded x̂0. Used by GuidedMixture.tsx. Stand-in: `dynamicThresholdModel` in
      `content/notes/part-6-neural-architectures/generative-models/diffusion-models/_shared/guided-sampling.ts`.
- [ ] **Masked (absorbing-state) discrete diffusion.** `maskingSchedule('linear' | 'cosine')` with `rate(t)` and
      `weight(t) = m'(t) / m(t)`; `absorbingForward(tokens, t, key, { maskId })`; `maskedDiffusionLoss(logits, tokens,
masked, t, schedule)`; and `unmaskSampler({ length, steps, schedule, predict: (tokens) => probs [L, V], order: 'random' |
'confidence' })` as an `Algorithm` with state `{ tokens, masked, revealedAt, t }`. A uniform-transition (D3PM)
      variant would serve the same note. Used by UnmaskingSampler.tsx. Stand-in: `maskRate`, `lossWeight`, `revealCounts`
      and `unmaskTrace` in `content/notes/part-6-neural-architectures/generative-models/diffusion-models/_shared/masked-diffusion.ts`.
- [ ] **NF-1 `layerLinearCost` and `attentionCost`: another user.** PatchCost.tsx (DiT multiply-adds per patch size)
      and VideoTokenBudget.tsx (full against factorised space-time attention pairs) compute 12·L·N·d² and 2·L·N²·d by hand.
      A factorised option, `attentionCost('factorised', { frames, perFrame })` giving F·P² + P·F² pairs, would serve the
      video figure. Stand-in: `transformerMultiplyAdds`, `transformerParameters` and `videoTokens` in
      `content/notes/part-6-neural-architectures/generative-models/diffusion-models/_shared/token-costs.ts`.
- [ ] **Conditional sampling by replacement (inpainting).** `sampleDiffusion` options gain
      `known?: { mask: boolean[], values: Float64Array, resample?: number }`: after each step the known coordinates are
      overwritten by a forward-noised copy, with RePaint-style renoising of one step repeated `resample` times. Used by
      ReplacementInpainting.tsx. Stand-in: `replacementInpaint` in `content/notes/part-6-neural-architectures/generative-models/diffusion-models/_shared/inpainting.ts` (steps
      `diffusionSampler` by hand). `gaussianMixtureTruth` could also expose its exact conditional given some coordinates
      (stand-in `exactConditional` in the same file).
- [ ] **Loss-weighting emphasis per log-SNR.** No gap beyond a convenience: `trainingEmphasis` in
      `content/notes/part-6-neural-architectures/generative-models/diffusion-models/_shared/noise-levels.ts` composes `x0ErrorWeight`, the schedule's dλ/dt and the EDM log-normal density.
      A `lossWeightDensity(schedule, weighting, { sampling: 'uniform-t' | { logNormal: [mean, sd] } })` returning the weight
      on the ε error per unit λ would make recipe comparisons one call.

### flow-matching-and-fast-sampling-1

- [ ] **Flow-matching trainer and reflow.** `flowMatchingLoss(model, x1, key, { path: 'linear' | 'trigonometric' | schedule,
coupling?: 'independent' | 'minibatch-ot', timeDensity?: 'uniform' | { logitNormal: [mean, sd] } })` returning the
      conditional flow-matching loss for a velocity `Module` on [x_t, t]; `trainFlowMatching(model, data, { steps, rate,
batch, key, onProgress })` on `trainStep`; and `reflowPairs(velocity, noise, { solver, steps })` giving the
      (z₀, z₁) coupling for a reflow round. Used by FlowMatchingPaths.tsx and ReflowStraightening.tsx. Stand-in:
      `trainFlows` in `content/notes/part-6-neural-architectures/generative-models/flow-matching-and-fast-sampling/_shared/flow-training.stage.ts` with `velocityNetwork`, `velocityOf` and `eulerPaths` in
      `content/notes/part-6-neural-architectures/generative-models/flow-matching-and-fast-sampling/_shared/velocity-net.ts`.
- [ ] **Exact straight-path velocity and flow map of a Gaussian mixture.** `gaussianMixtureTruth` could expose
      `velocity(x, t, path)` (the marginal velocity E[x₁ − x₀ | x_t] of an interpolant path, noise at t = 0) and
      `flowMap(x, r, t, { steps })` (the exact displacement over [r, t], whose quotient by t − r is the mean-flow average
      velocity). Used by AverageVelocity.tsx, InterpolantPaths.tsx, SolverComparison.tsx and the 1-D few-step figures. Stand-in:
      `exactVelocity`, `exactPaths`, `averageVelocity`, `interpolantCoefficients` and `interpolantDensity` in
      `content/notes/part-6-neural-architectures/generative-models/flow-matching-and-fast-sampling/_shared/exact-flows.ts` (via `defineSchedule` over u = 1 − t).
- [ ] **Per-sample noise levels in the diffusion step functions.** `diffusionSampler` steps a whole batch at one time;
      distillation and consistency training need one step with a different σ per row: `ddimStep(x, denoised, from: number[],
to: number[])` and `heunStep(denoise, x, from, to)` for the EDM ODE dx/dσ = (x − D)/σ. Used by
      ConsistencyDistillation.tsx and ProgressiveDistillation.tsx. Stand-in: `ddimStep`, `heunStep` and `ddimSample` in
      `content/notes/part-6-neural-architectures/generative-models/flow-matching-and-fast-sampling/_shared/few-step.ts`.
- [ ] **Consistency models.** `consistencyParameterisation({ sigmaMin, sigmaData })` giving c_skip(σ) = σ_d² / ((σ −
      ε)² + σ_d²) and c_out(σ) = σ_d (σ − ε) / √(σ_d² + σ²) (beside `edmPreconditioning`);
      `consistencyDistillationLoss(student, target, teacher, x0, key, { levels, solver: 'heun' | 'euler', distance:
'l2' | 'pseudo-huber' })` and `consistencyTrainingLoss` (no teacher); and `consistencySample(f, key, { levels: number[]
})` for multistep sampling with re-noising √(τ² − ε²). Used by ConsistencyDistillation.tsx. Stand-in:
      `consistencyCoefficients` and `consistencyFunction` in `content/notes/part-6-neural-architectures/generative-models/flow-matching-and-fast-sampling/_shared/few-step.ts`, `trainConsistency` (with an EMA target
      by `treeMap`) in `content/notes/part-6-neural-architectures/generative-models/flow-matching-and-fast-sampling/_shared/few-step.stage.ts`.
- [ ] **Progressive distillation.** `progressiveDistillationTarget(x, xTwoSteps, from, to)` (the denoised value whose
      single DDIM step lands on two teacher steps) and a `distilProgressive(teacher, student, { grid, rounds, steps })`
      loop. Used by ProgressiveDistillation.tsx. Stand-in: `distilProgressive` in `content/notes/part-6-neural-architectures/generative-models/flow-matching-and-fast-sampling/_shared/few-step.stage.ts`.
- [ ] **Mean-flow loss (optional).** `meanFlowLoss(model, x0, x1, r, t)` building the target v + (t − r)(∂_r u + (∇u) v)
      with `jvp` and a stop-gradient, and a shortcut-model self-consistency target `shortcutTarget(model, x, t, d)`. No
      figure trains one yet (AverageVelocity.tsx uses the exact flow); they would let the mean-flow note train a model.

### omai-0.1.14 integration: :rl (2026-12-06)

- `tabularIql` is about 3 times slower than the site's former loop: the implicit Q-learning figure's study (10 values of
  τ × 10 datasets × 80 backups on a 45-cell grid) went from 121 ms to 391 ms in node, and to about 1.2 s at its maximum
  of 30 datasets. It runs in `useMemo` in `OfflineBridge.tsx`; the per-backup tensor work (`expectile` along an axis,
  `where`, `matmul` on 180 × 45) dominates on tables this small. Results are identical.
- `expectile` on one small sample costs about 9 µs (a 101-point curve over τ: 0.9 ms against 0.01 ms for the
  reweighted-mean loop); fine for drags, noted for tight loops.
- `selectQuery` breaks near-ties (within 1e-12) towards the earlier candidate. A pair and its mirror (d and −d) score
  the same up to rounding, so the preference figure's informative-query runs now differ from the site's former
  strict-maximum rule from comparison 19 on; the note's numbers were updated. Behaviour note, not a bug.
- `trpoLineSearch` accepts a trial only when KL < maxKl (strict); the site's trace used ≤. No visible effect.
- Modified policy iteration: `policyEvaluationAlgorithm({ init })` is integrated (`gpi.ts` no longer overrides
  `init`), but `modifiedPolicyIterationAlgorithm` is not in 0.1.14, so `gpiTrace` stays composed and the item stays
  open.
- `trainingAlgorithm` state's `returns` materialises the whole list on each read; three policy-method stages read the
  last return every episode and now use `recentEpisodes(state, 1)`.
- `decisionTransformer` now takes about 2.7 ms per gradient step at context 4, width 16, one layer and batch 16 on
  cart-pole data (3.3 ms with `lastBlockAtStatesOnly: false`), down from about 15 ms, so the decision-transformer figure
  could train the real model instead of RvS. Not switched here: it changes the figure's method and prose.

### omai-0.1.14 integration: :stats (2026-12-06)

- `gamlssExtended('bccg')` (and `'bccgLog'`): the ν derivatives (gradient and every Hessian entry with ν) are exactly 0
  at ν = 0, where the density is taken on its log-normal branch, which is constant in ν; between |ν| ≈ 1e-7 and 1e-6
  d²ℓ/dν² loses digits to cancellation (−5 and −4.90234375 against −4.9027). The family's start puts ν at exactly 0, so
  `gamlssAlgorithm` with `init: 'start'` never moves ν: on the growth chart (seed 1, n = 1000, smooth μ, σ and ν) RS
  stops at global deviance 5760.8 with ν ≡ 0 and EDF 0.03, 0.16 and 0 for μ, σ and ν, against 5739.6 with EDF 10.0, 2.0
  and 3.0 from a start off ν = 0. Site workaround: `gamlss-growth.stage.ts` replaces the family's ν start by 0.001
  (`BCCG_NU_START`). Wanted: derivatives continuous through ν = 0 (the expansion of the density in ν about 0) or a ν
  start off 0.
- `gamlssAlgorithm` `rs` from `init: 'start'` with BCCG (ν started at 0.001) takes 22 cycles and 2.5 s in node on the
  growth chart (about 115 ms a cycle); the site's former start (λ = 1 on every block, BCCG at [mean, log 0.1, 0.5])
  reached the same optimum in 15 cycles and 1.2 s. Same fit; P-14 (per-call cost of `tensorExtendedFamily`) is unchanged.
- `eulerMaruyamaLogLikelihood` calls the drift and the diffusion once per observation time, so a network SDE on 16 paths of
  100 steps makes 100 small network passes per loss. The neural SDE figure passes each transition as a two-point path
  (one batched pass, the same likelihood for a time-homogeneous SDE); its 300 Adam steps still take 1.18 s against 0.81 s
  for the former hand-written Gaussian negative log-likelihood. Results identical. Wanted: one batched evaluation over all
  start states (when the coefficients do not read t), or an option for it.
- `boxCoxColeGreen` moments by quadrature: mean and variance at 121 positions take about 11 ms, called on every drag of
  the GAMLSS generative figure; fine, noted. Its NaN moments (mean for −1 ≤ ν < 0, variance for −2 ≤ ν < 0) replace the
  site's 400-quantile approximations, which were finite where the moments do not exist.
- `kMeans.fit(..., { key })` seeds k-means++ from a key derived from the fit key, not from the key itself, so it gives
  other centres than `initialCentres(x, k, 'k-means++', key)` + `lloydAlgorithm` with the same key; the acoustic-units
  figure's numbers moved (prose updated). Behaviour note, not a bug.

### omai-0.1.14 integration: :repr (2026-12-06)

Engine bugs and mismatches found while moving the representation-learning, geometric-deep-learning and
working-with-llms figures onto 0.1.14.

- **`steerCoefficients` does not broadcast over angles.** `steerCoefficients(coefficients /* [5] */, angles /* [n] */)`
  throws a concat shape error for n > 1; one angle works. `geometric-deep-learning/_shared/steerable.ts` repeats the
  coefficients once per angle as a workaround.
- **`poincareDistance` floors its denominator at 1e-15.** `maximum((1 - |u|²)(1 - |v|²), 1e-15)` is far too large near
  the boundary: two deep siblings of a Sarkar embedding at tau 12 (depth 3) get 0.0096 against the true 23.25.
  `embeddingDistortion(..., 'poincare')` inherits the error (worst distortion jumps at tau·depth near 17 to 24 instead
  of about 40). A floor near 1e-300, or the arcosh written as 2 asinh(|u - v| / sqrt(denominator)) with the
  denominator from the factored form, would fix it. `_shared/hyperbolic.ts` keeps its own distance and Poincaré
  distortion for now, so **Tree embeddings and distortion** and **Poincaré-ball operations** stay unchecked.
- **`geodesic` returns NaN near the boundary.** Points with 1 - |z| below about 4e-14 (Sarkar at tau 11 or more,
  depth 3) give NaN arc points. `_shared/hyperbolic.ts` keeps `geodesicArc` for the drawing.
- **`poincareEmbedding` is slow at batch size 1.** The figure's run takes 4.4 s at `batchSize: 1` against 0.25 s for
  the old hand loop (one pair per step), and 0.9 s at the default batch of 10, which the figure now uses (its caption's
  mean average precision moved from 0.72 to 0.69 in the plane and from 0.94 to 0.95 in the disc).
- **`intrinsicDimension({ method: 'mleCorrected' })` mixes two corrections.** It averages the inverse estimates over
  points (MacKay and Ghahramani) but divides each by k - 2 (Levina and Bickel's correction of d itself). MacKay and
  Ghahramani's average uses k - 1, which is unbiased for 1/d. With k - 2 the curve on 1000 points of the Swiss roll
  reads 1.02 at k = 3 and 1.50 at k = 5 against the true 2 (the k - 1 form reads 2.04 and 2.00). The site rescales the
  engine's curve by (k - 1) / (k - 2). Wanted: `'mleCorrected'` with k - 1, or an option for the denominator.
- **`reciprocalRankFusion` has no notion of an item a retriever did not return.** Every entry of every list gets a
  rank, so a chunk that BM25 scored minus infinity still adds 1 / (k + rank) from that list. The retrieval-pipeline
  figure composes `fuseRetrieved` (one engine call per list, terms only where the score is finite); the
  **Reciprocal rank fusion: items a retriever did not return** item of working-with-llms-1 stays open.
- **`anisotropy` and `procrustesSimilarity` throw on degenerate input** (a zero row; a representation with no
  variance). The similarity figure guards Procrustes and scores such a pair 0; a documented 0 or NaN return would
  save the guard.
- **`maskTokens` random replacements are uniform over the whole vocabulary**, the mask id included, where BERT draws
  ordinary words. Harmless in the two figures; an `exclude` list (or a `replaceFrom` range) would match BERT.
- **Graph self-supervision is DGI only.** `dgiLoss` replaced the DGI objective of `pretrain.stage.ts`; GRACE,
  GraphMAE, BGRL, `dropEdges` and `maskFeatures` are still composed there, so **Graph self-supervised objectives**
  stays unchecked.
- **`datasets.twoViews` does not cover the two-view gap.** It has shared factors and isotropic private noise but no
  private factors with their own directions and scale, which TwoViewCca.tsx draws; the stand-in stays.
- **No tensor-field layer for the irreps.** The engine has spherical harmonics, Wigner-D, Clebsch-Gordan and
  `tensorProduct`, but no equivariant layer; `_shared/irreps.ts` keeps its Cartesian l ≤ 1 forms, which match the
  worked example. **Irreducible representations of SO(3) and O(3)** stays unchecked.
- **No site users yet** for `infoNce` `extraNegatives` and `spanMask`; their items stay unchecked until a figure uses
  them.

### omai-0.1.14 integration: :logic (2026-12-06)

- **`hingeMrfMap` (interior, squared hinges) is accurate to about 2e-5 at a bound.** `hingeMrfMap(1, [{ weight: 1,
constant: 0, terms: [[0, 1]], squared: true }])` returns y = 1.9e-5 instead of 0 (objective 4e-10, so the QP stops on
  the objective, not on y); the voting chain with the friendship weight at 0 gives (3.0e-5, 3.0e-5, 2.9e-5) for a MAP of
  zeros. Linear hinges are exact (1e-13). SoftLogicMap.tsx rounds its readouts to three decimals and counts a potential
  as satisfied below 1e-4. Wanted: a tighter stopping rule on the primal variables, or a final active-set polish.
- **`hingeMrfMap` (interior, linear hinges) returns the middle of a tied optimal face, not a vertex.** At prior weights
  where two vertices of the voting-chain LP tie (0, 0.5 and 1 with the default evidence) the MAP state is an interior
  point such as (0.52, 0.32, 0.2) where the old simplex stand-in gave the vertex (0.2, 0, 0.2). Both are optimal; the
  caption now says so. A `vertex: true` option (crossover) would keep the "linear hinges sit at vertices" picture.
- **`groundSoftLogic` labels a rule without a body with a leading space** (`" -> ~votes(bob)"`). Cosmetic.
- **`groundSoftLogic` drops ground rules no truth values can violate**, so a readout of "ground potentials" counts 9
  rather than 11 when an observed voter is at 0 or 1. Correct behaviour, noted because it changes a count the figure
  shows.
- **`compileProblogQuery` circuits are about 13x slower than the dense form for DeepProbLog addition.** Nineteen
  compiled queries `addition(s)` (circuit sizes 2 to 65) evaluated on [32, 10] softmax tensors take 4.5 ms per
  gradient step against 0.35 ms for the constant 100-by-19 matrix; the whole stage run goes from 1.2 s to 4.2 s, with
  identical accuracies. Acceptable in the worker. Batched evaluation of several queries of one program over a shared
  circuit would close most of the gap.
- **`PlateVariable.aggregates` works but has no site user yet.** A probe adding Student.ranking on
  `{ aggregate: 'mean', node: 'grade', values: [0, 1, 2] }` to the school model grounds and queries correctly (bob with
  an A and a C gets mean B), but StudentsCourses.tsx draws only single-valued slot chains, so **Aggregate parents in
  plate models** stays unchecked until the figure adds an aggregate attribute.

### sequence-to-sequence-learning-1

Sub-chapter `part-6-neural-architectures/sequence-models/sequence-to-sequence-learning`. CTC (`omai-engine/losses`:
`ctc`, `ctcTrellis`, `ctcForcedAlignment`, `ctcGreedyDecode`) and `beamSearch` covered what the notes needed. Two
general methods are missing; stand-ins live in `sequence-to-sequence-learning/_shared/seq2seq.ts`.

- **`attentionScore`: the classical attention score functions** (used by luong-attention/ScoreGeometry.tsx; stand-ins
  `score`, `effectiveQuery`, `attentionWeights`). Sketch:

  ```ts
  type ScoreKind = 'dot' | 'scaled-dot' | 'general' | 'additive'
  interface ScoreParams { W?: Tensor /* general: [dq, dk] */; Wq?: Tensor; Wk?: Tensor; v?: Tensor /* additive */ }
  // queries [T, dq], keys [S, dk] -> scores [T, S]; works on traced tensors so the parameters train with fit
  attentionScore(kind: ScoreKind, queries: Tensor, keys: Tensor, params?: ScoreParams): Tensor
  // softmax over S, optionally restricted to a window [p - D, p + D] and multiplied by exp(-(s - p)^2 / (2 (D/2)^2))
  // (Luong local-p); centres [T] may be traced so p_t = S * sigmoid(...) is learnable
  attentionWeights(scores: Tensor, opts?: { mask?: Tensor; local?: { centres: Tensor; halfWidth: number } }): Tensor
  ```

- **`pointerGeneratorMixture`: copy/generate mixture over an extended vocabulary** (used by
  pointer-networks-and-copying/CopyGate.tsx; stand-in `pointerGenerator`). Sketch:

  ```ts
  // pVocab [V], attention [n], sourceIds [n] (ids in the extended vocabulary, >= V for source-only words), pGen in [0, 1]
  // -> P [V + extra] = pGen * pVocab (padded) + (1 - pGen) * scatterAdd(attention, sourceIds); differentiable in all inputs
  pointerGeneratorMixture(pVocab: Tensor, attention: Tensor, sourceIds: Int32Array, pGen: Tensor | number, extra: number): Tensor
  extendedVocabulary(vocab: string[], source: string[]): { words: string[]; sourceIds: Int32Array }
  ```

  A general `scatterAdd` (segment sum) on traced tensors would cover the core of it.

### block-design-1 (2026-12-06)

Sub-chapter `part-6-neural-architectures/transformers/block-design`. `blocks.topKRouting`, `blocks.expertChoiceRouting`,
`rmsNorm`, `layerNorm`, `glu`/`reglu`/`geglu`/`swiglu`, `gelu` and `silu` covered the rest. Three routing rules
are missing; stand-ins live in `transformers/block-design/_shared/moe-routing.ts` (used by
mixture-of-experts-routing-variants/RoutingVariants.tsx).

- **Capacity for top-k token choice** (stand-in `tokenChoice`, `withCapacity`). `switchRouting` caps only k = 1.
  Sketch: `topKRouting(logits, k, { capacity?: number, priority?: 'order' | 'score' })`: each expert keeps at most
  `capacity` of the tokens that chose it (first in token order, or highest router score), and `dispatch` marks only the
  kept pairs; also return `requested` `[T, E]` (before the cap) so the dropped requests can be shown.
- **Soft mixture of experts** (Puigcerver et al. 2024; stand-in `softMixture`). Sketch:

  ```ts
  // logits [T, E * p] = X Phi; dispatch = softmax over tokens (axis 0), combine = softmax over slots (axis -1)
  softMixtureRouting(logits: TensorLike, slotsPerExpert: number): { dispatch: Value; combine: Value }
  // and MixtureOfExperts({ routing: 'soft', slotsPerExpert }) with output Y = C f(D^T X), slot j run by expert floor(j / p)
  ```

- **Hash routing** (Roller et al. 2021; stand-ins `hashRouting`, `randomHashTable`, `balancedHashTable`). Sketch:
  `hashRouting(ids: Int32Array, table: Int32Array, numExperts, { capacity? }) => Routing` (no router parameters);
  `hashTable(vocabSize, numExperts, { kind: 'random', key } | { kind: 'balanced', counts })`, the balanced table placing
  ids by decreasing frequency into the expert with the smallest total so far.
- **Shared experts** (DeepSeekMoE; no site user yet, the note's diagram only): `MixtureOfExperts` option
  `sharedExperts: n` adding n always-on experts outside the router.

### pretraining-and-scaling-1 (2026-12-06)

Figures of `neural-scaling-laws`, `compute-optimal-training`, `data-constrained-scaling` and
`language-model-pretraining`.

- [ ] **Scaling-law fit.** `fitScalingLaw(runs: { n: number; d: number; loss: number }[], options?: { irreducible?:
boolean; loss?: RobustLoss; fScale?: number; starts?: number[][] }): { E, A, B, alpha, beta, cost, pcov }` in
      `omai-engine/stats` (or `learn`): least squares of log L against
      `log(exp(a - alpha ln N) + exp(b - beta ln D) + exp(e))` (Hoffmann et al.'s parameterisation; Huber on the log loss
      as an option), from a grid of starts, keeping the best; `irreducible: false` drops the `exp(e)` term. Used by
      ScalingLawFit.tsx. Stand-in: `fitLossLaw` in
      `content/notes/part-6-neural-architectures/large-language-models/pretraining-and-scaling/_shared/scaling-laws.ts`
      (`curveFit` over 8 starts).
- [ ] **Allocations of a fitted law.** `computeOptimal(law, C): { n, d, loss }` (closed form
      `N = G (C/6)^(beta/(alpha+beta))`, `G = (alpha A / (beta B))^(1/(alpha+beta))`), `tokensForLoss(law, n, loss)` and
      `inferenceOptimal(law, loss, inferenceTokens): { n, d, training, inference, total }` (Sardana et al. 2024: minimise
      `6ND + 2N·inferenceTokens` at a fixed loss; a root of the derivative in ln N by `brentq`). Beside the fit. Used by
      ComputeOptimal.tsx and InferenceAware.tsx. Stand-in: the same `scaling-laws.ts`.
- [ ] **Data-constrained law.** `effectiveTokens(unique, tokens, rStar = 15.39)` and
      `dataConstrainedLoss(law, n, d, unique, { rStarData, rStarParams })` (Muennighoff et al. 2023: repeated tokens and
      parameters beyond the compute-optimal size for the unique tokens discounted exponentially). Used by RepeatedData.tsx.
      Stand-in: the same `scaling-laws.ts`.
- [ ] **Sequence packing.** `packSequences(lengths: number[], seqLen: number, method: 'concatenate' | 'best-fit' |
'pad'): { doc: number; pos: number }[][]` (best-fit decreasing over pieces of at most `seqLen`, Ding et al. 2024) and
      `documentAttentionMask(row, { causal: true, sameDocument: boolean }): boolean[][]` in `omai-engine/text` (or `nn`,
      where a transformer could take the mask). Used by DocumentPacking.tsx. Stand-in: `packSequences`, `packingCosts` and
      `attentionMask` in `.../pretraining-and-scaling/_shared/packing.ts`.

### multimodal-language-models-1 (2026-12-06)

Figures of `vision-language-connectors`, `training-multimodal-language-models`, `native-multimodal-models`,
`speech-and-audio-language-models` and `vision-language-action-models`. Stand-ins live in
`content/notes/part-6-neural-architectures/large-language-models/multimodal-language-models/_shared/multimodal-tokens.ts`.

- [ ] **Bin bounds for `kBinsDiscretizer`.** A `range` option for the uniform strategy: `kBinsDiscretizer({ nBins,
strategy: 'uniform', range: [lo, hi] | { quantiles: [qLo, qHi] }, clip: true })`, edges `linspace(lo, hi, nBins + 1)`
      with values outside clipped to the edge bins (sklearn's KBinsDiscretizer has no such option; RT-2 bins between the
      minimum and maximum, OpenVLA between the 1st and 99th percentiles of each action dimension). Used by ActionBinning.tsx.
      Stand-in: `actionBins` (engine `quantile` for the bounds, `kBinsDiscretizer` fitted to the clipped sample).
- [ ] **Any-resolution tiling.** `anyResolutionGrid(width, height, { tile, minTiles = 1, maxTiles }): { cols, rows,
resized: [w, h], crops }` with an option `thumbnail` adding one view (InternVL 1.5's rule: grids of at most
      `maxTiles` tiles ordered by tile count, closest aspect ratio wins, ties go to the larger grid when the image covers
      more than half of it), perhaps in an image-preprocessing module beside resizing. Used by ImageTiling.tsx. Stand-in:
      `tileGrid`.
- [ ] **Block attention masks.** Extend the `documentAttentionMask` sketched under pretraining-and-scaling-1 with
      bidirectional spans: `attentionMask(length, { causal: true, sameDocument?: number[], bidirectional?: [start, end][] })`
      (Transfusion: causal over text, full attention among the patches of one image; prefix-LM masks are the same shape).
      Used by InterleavedStream.tsx. Stand-ins: `interleave`, `lossMask`, `attentionMask`.

### recurrent-networks-2 (2026-12-06)

Sub-chapter `part-6-neural-architectures/sequence-models/recurrent-networks`. The cells, `recurrent` (stacked and
bidirectional), `scan`, `jacrev`, `stopGradient`, `eigvals`, `ridgePath` and `solveIvp` covered the general
work. Three general methods are missing; stand-ins live in `recurrent-networks/_shared/`.

- **`truncatedBptt` and `gradientByLag`** (used by truncated-backpropagation-through-time/TruncationWindow.tsx;
  stand-ins `truncationStart`, `adjointNorms`, `lagProfile` in `_shared/recurrent.ts`). Sketch:

  ```ts
  // fit option: every k1 steps, backpropagate the losses since the last update through the last k2 states,
  // carrying the hidden state across chunks (stopGradient at each window start)
  interface TruncateOptions { k1: number; k2: number }
  fit(model, data, { ..., truncate?: TruncateOptions })
  // ‖∂L_t/∂h_k‖ for every loss step t and state step k ≤ t of a recurrent cell along one trajectory
  gradientByLag(cell: (x: Value, h: Value) => Value, inputs: Value /* [T, m] */, h0: Value,
    lossGrad: (t: number, h: Value) => Value /* ∂L_t/∂h_t */): number[][] /* [T][T], NaN above the diagonal */
  ```

- **`echoStateNetwork`** (used by echo-state-networks/ReservoirForecast.tsx through esn.stage.ts; stand-ins
  `makeReservoir`, `reservoirStates`, `fitReadout`, `runEsn` in `_shared/reservoir.ts`). Sketch:

  ```ts
  interface ReservoirOptions { units: number; spectralRadius: number; leak: number; inputScale: number;
    density?: number; bias?: number }
  reservoir(opts: ReservoirOptions, key: Key): Reservoir             // W rescaled by eigvals, W_in uniform
  reservoirStates(res: Reservoir, inputs: Value /* [T, m] */, x0?: Value): Value  // [T, N], leaky tanh update
  esnFit(res, inputs, targets, { washout: number; ridge: number }): EsnModel      // ridge readout on [1, u, x]
  esnGenerate(model, steps: number, { teacher?: Value }): Value      // teacher forced or free running
  ```

- **`ntmAddressing`** (used by neural-turing-machines-and-memory-networks/CopyTaskMemory.tsx; stand-ins
  `contentWeights`, `interpolate`, `shift`, `sharpen`, `read`, `write` in `_shared/memory.ts`). Sketch, all
  differentiable so a controller can be trained with `fit`:

  ```ts
  interface HeadParams { key: Value; beta: Value; gate: Value; shift: Value /* softmax over allowed shifts */; gamma: Value }
  ntmAddress(memory: Value /* [N, M] */, previous: Value /* [N] */, head: HeadParams): Value  // content → interpolate → shift → sharpen
  ntmRead(memory: Value, w: Value): Value                                  // [M]
  ntmWrite(memory: Value, w: Value, erase: Value, add: Value): Value       // [N, M]
  ```

### training-and-analysis-1 (2026-12-06)

Sub-chapter `part-6-neural-architectures/transformers/training-and-analysis`. `blocks.TransformerLM`, `fit` with
`clipNorm` and `onBatchEnd`, `adamw` with schedules, `warmupCosineDecay`, `joinSchedules`, `multiTransform`,
`scaleByAdam`, `layerCost`, `logsumexp` and `nurseryRhymes` covered the general work. Five general methods are
missing; stand-ins live in `training-and-analysis/_shared/` where a figure needs one.

- **`transformerCost`** (used by transformer-parameter-and-flop-accounting/CostCalculator.tsx and DecodingRoofline.tsx;
  stand-ins `parameterCounts`, `forwardFlops`, `trainingFlops`, `decodeFlops`, `kvBytesPerToken`, `decodeStep` in
  `_shared/transformer-cost.ts`). `networkCost` has no attention, KV cache or roofline. Sketch:

  ```ts
  interface TransformerShape { width: number; layers: number; heads: number; kvHeads: number; ffnWidth: number;
    gated: boolean; vocabulary: number; tied: boolean }
  transformerCost(shape): { embedding; attention; feedForward; norms; head; total; nonEmbedding }  // parameters
  transformerFlops(shape, { keys: number }): { projections; scores; feedForward; head; total }    // forward, per token
  kvCacheBytes(shape, { tokens: number; bytesPerValue?: number }): number
  roofline({ flops, bytes }, device: { peakFlops: number; bandwidth: number }): { time; bound: 'compute' | 'memory'; intensity }
  ```

- **`warmupStableDecay`** (used by transformer-optimisers-and-learning-rate-schedules/ScheduleRace.tsx through
  schedule-runs.stage.ts; stand-in `warmupStableDecay` in `_shared/schedules.ts`, built from `joinSchedules`). Sketch:

  ```ts
  warmupStableDecay({ peak, warmupSteps, totalSteps, decaySteps, end = 0, cooldown: 'linear' | 'sqrt' | 'cosine' }): LearningRateSchedule
  ```

- **QK normalisation in `TransformerBlock`** (no stand-in; training-stability-at-scale/LogitGrowth.tsx shows weight
  decay, z-loss and `softCap` instead). Sketch: `TransformerBlock(dim, heads, { qkNorm?: 'rms' | 'layer' })`, a
  learned-gain RMSNorm on each head's queries and keys after projection and before rope, also on `TransformerLM`.
  A matching `zLoss(logits, coefficient)` objective helper would replace the inline `mean(square(logsumexp(...)))`
  in `_shared/char-model.ts` (`blocks.routerZLoss` exists for routers only).

- **`muon`** (no site user yet; described in transformer-optimisers-and-learning-rate-schedules). Sketch, an
  optimiser for 2-D parameters to pair with `adamw` through `multiTransform`:

  ```ts
  muon({ learningRate, momentum = 0.95, nesterov = true, nsSteps = 5, weightDecay = 0,
    scale?: 'jordan' | 'moonlight' /* 0.2·sqrt(max(A, B)) */ }): GradientTransformation
  newtonSchulzOrthogonalise(m: Value /* [A, B] */, steps = 5, coefficients = [3.4445, -4.775, 2.0315]): Value
  ```

- **`mupScales` and `coordinateCheck`** (used by maximal-update-parameterisation/CoordinateCheck.tsx through
  mup.stage.ts; stand-ins in `_shared/mup.ts`). Sketch:

  ```ts
  // per-parameter initialisation std and learning-rate multipliers for SP or µP (Adam), relative to a base width
  mupScales(params: Params, { baseShapes: Params; optimiser: 'adam' | 'sgd' }): { std: Params<number>; lr: Params<number> }
  // train a model builder at several widths for a few steps; RMS change of each named activation per width
  coordinateCheck(build: (width: number) => { model; forward }, widths: number[], { steps; optimiser; data }): Record<string, number[]>
  ```

### generative-models-1 (2026-12-06)

- [ ] **Variational bound of a DDPM.** `diffusionElbo(model: DiffusionModel, betas: number[], x0: TensorLike, key, {
reverseVariance: 'beta' | 'posterior', draws = 1 }): Value /* [N] nats */` in `omai-engine/stochastic`: L_T + Σ_{t≥2}
      KL(q(x_{t−1} | x_t, x_0) ‖ p_θ(x_{t−1} | x_t)) + L_0 with a Gaussian L_0 for continuous data, one noise draw per point
      and step (Ho et al., 2020, eq. 5). Used by FamilyComparison.tsx (deep-generative-models-compared). Stand-in:
      `diffusionBound` in `content/notes/part-6-neural-architectures/generative-models/_shared/family-runs.ts`.
- [ ] **Mode coverage and high-quality share of samples against a dataset's truth.** `modeCoverage(samples, truth: {
logProb, posterior }, reference: TensorLike, { quantile = 0.01, share = 0.2 }): { precision, hit, total, counts }`
      (Srivastava et al., 2017; Metz et al., 2017): a sample is high quality when its true log density is at least the
      quantile of the reference points', and a mode is hit when it holds `share` of its expected count. Used by
      FamilyComparison.tsx and GanExplorer.tsx (gan.stage.ts). Stand-ins: the scoring in `trainFamily` in
      `.../generative-models/_shared/family-runs.ts` and `coverage` in
      `.../generative-adversarial-networks/generative-adversarial-network/gan.stage.ts`.
- [ ] **Other users of open items.** `family-runs.ts` also composes a VAE trainer with a learned decoder noise scale
      and a held-out ELBO over several draws (the `autoencoderRun` item), a RealNVP stack and a persistent
      contrastive-divergence trainer over `ulaKernel` chains with restarts (TR-10), and a flow-matching trainer (the
      flow-matching-and-fast-sampling-1 item). Each would shrink to one call.

### attention-variants-1 (2026-12-06)

Sub-chapter `part-6-neural-architectures/transformers/attention-variants`. `attention` (with `softCap` and
`enableGqa`), `scaledDotProductAttention`, `rmsNorm`, `entropy`, `blocks.TransformerLM` with `fit` and `adamw`,
`tapContext` for the attention weights, and the random samplers covered the general work. Four general methods are
missing; stand-ins live in `attention-variants/_shared/`.

- **`pagedKvCache`** (used by paged-attention/PagedAllocation.tsx; stand-in `simulateServing` and its paged allocator
  in `_shared/paged-kv-cache.ts`). A block allocator with per-sequence block tables, reference counts for shared
  prefix blocks, copy-on-write and all-or-nothing preemption, plus a contiguous baseline. Sketch:

  ```ts
  pagedKvCache({ blocks: number, blockSize: number }): {
    admit(id, tokens: number, { prefix?: number[] /* token ids, full blocks shared by hash */ }): boolean
    append(id): { ok: boolean; newBlock?: number }   // one token; a new block when the last is full
    fork(id, child): void                              // share every block (refcount + 1), copy-on-write on append
    free(id): void; table(id): number[]; slots(): Uint8Array /* free | reserved | token | shared */
    stats(): { allocated: number; stored: number; free: number }
  }
  ```

- **`ringAttentionAlgorithm`** (used by ring-attention/RingSteps.tsx; stand-in `ringAttentionSteps` in
  `_shared/ring-attention.ts`). The ring schedule over the online-softmax merge of ST-4's `flashAttentionAlgorithm`;
  both could share one exported merge (`onlineSoftmaxMerge(state, scores, values)`). Sketch:

  ```ts
  ringAttentionAlgorithm(q, k, v, { devices: number, causal?: boolean, layout?: 'contiguous' | 'striped' | 'zigzag', scale? })
    // one ring step per algorithm step; state { t, owner: number[], holds: number[], max [n], normaliser [n],
    //   accumulator [n, dv], folded [n, n] (step or NaN), work [step][device], output }
  ```

- **`kvCacheBytes` for latent attention, and decode intensity** (used by multi-query-and-grouped-query-attention/
  KvHeadSweep.tsx and multi-head-latent-attention/LatentWidthSweep.tsx; stand-ins in `_shared/cache-arithmetic.ts`).
  Extends training-and-analysis-1's `kvCacheBytes` sketch with an attention kind. Sketch:

  ```ts
  kvCacheBytes(shape, { tokens, batch = 1, bytesPerValue = 2,
    attention?: { kind: 'gqa'; kvHeads: number } | { kind: 'mla'; latent: number; ropeWidth: number } }): number
  decodeAttentionIntensity(shape, attention, bytesPerValue): number  // FLOPs per byte of cache read: 2h/(g b) or 2h(2dc+dR)/((dc+dR) b)
  ```

- **`MultiHeadLatentAttention` module** (no site user yet; described in multi-head-latent-attention). DeepSeek-V2 attention
  with a down-projected key-value latent, per-head up-projections, a decoupled shared rotary key, optional query
  compression, absorbed weights for decoding and a cache of `[B, T, dc + dR]`. Sketch:
  `new MultiHeadLatentAttention(dim, heads, { headDim, latent, ropeWidth, queryLatent?, absorb?: boolean })`, with
  `TransformerBlock` and `TransformerLM` taking `attention: 'mla'`.

- **A learned sink in `attention`** (no site user yet; described in attention-sinks). Softmax over the keys plus one
  extra logit with a zero value (Miller's softmax₁ when it is 0; a learned per-head bias in gpt-oss). Sketch:
  `attention(q, k, v, { sink?: number | TensorLike /* per head */ })` and `GroupedQueryAttention(..., { sink: 'learned' })`.

### fine-tuning-and-alignment-1

- **Hinge (SLiC) preference loss in `omai-engine/losses`** (used by preference-optimisation-variants/
  PreferenceLosses.tsx; stand-ins in `_shared/preference-losses.ts` (`marginLoss('hinge')`) and `_shared/toy-policy.ts`
  (`preferenceTerm('hinge')`), both `sum(relu(sub(1, z)))`). `dpo`, `ipo`, `kto`, `orpo` and `simpo` exist; the hinge
  member of the same margin family does not. Sketch, matching `dpo`'s argument shape:

  ```ts
  slic(batch: { policyChosen, policyRejected, referenceChosen?, referenceRejected? }, { beta = 0.1, margin = 1 }): Tensor
    // mean of max(0, margin − beta·h), h = (πc − refc) − (πr − refr); reference-free when the reference terms are absent
  ```

- **Best-of-n and tilted distributions over a finite pool** (used by reward-model-overoptimisation/
  EnsembleOveroptimisation.tsx and reward-models/Overoptimisation.tsx; stand-ins `bestOfNWeights`, `bestOfNKl` in
  `_shared/reward-model.ts` and `bestOfNCurve`, `tiltedCurve` in `_shared/overoptimisation.ts`). Selection by a score
  over M equally likely candidates: the exact law of the best of n draws (with or without replacement), and the
  KL-regularised optimum π ∝ π₀ exp(s/β), each with its KL divergence from the uniform base and expectations of other
  scores. Sketch:

  ```ts
  bestOfN(scores: number[], n: number, { replacement = true }): { weights: Float64Array; kl: number; expect(values: number[]): number }
  tilted(scores: number[], beta: number, { logBase?: number[] }): { weights: Float64Array; kl: number; expect(values: number[]): number }
  ```

### fine-tuning-and-alignment-2 (2026-12-06)

- **Model merging on parameter vectors** (used by model-merging/MergeLandscape.tsx and model-merging/TiesSteps.tsx;
  stand-ins `taskVector`, `averageMerge`, `taskArithmetic`, `tiesMerge`, `slerp` and `curvatureWeightedMerge` in
  `fine-tuning-and-alignment/_shared/model-merging.ts`). The spec's `taskVectorMerge`. No omai-engine function combines
  the weights of several models of one shape. Sketch, on flat vectors or on matching parameter trees:

  ```ts
  mergeModels(base: Tensor | null, models: Tensor[], {
    method: 'average' | 'task-arithmetic' | 'ties' | 'dare' | 'slerp' | 'fisher',
    lambda = 1,          // scale of the merged task vector
    density = 0.2,       // ties: fraction of entries kept per task vector; dare: 1 − drop rate
    weights?: number[],  // per-model weights (average, task arithmetic)
    t = 0.5,             // slerp position, two models only
    fishers?: Tensor[],  // fisher: diagonal curvature per model
    key?: Key,           // dare: seeded drops
  }): { merged: Tensor; trace?: { trimmed: Tensor[]; elected: Tensor; agreeing: Tensor; conflicts: number } }
  ```

### autoencoders-3 (2026-12-06)

- **Free bits and per-dimension KL in the VAE objective** (used by posterior-collapse/CollapseTraining.tsx; stand-in:
  the `freeBits` option and `klPerDim` history added to `autoencoders/_shared/autoencoder-run.ts`, which now takes its
  warm-up from the engine's `klWarmup`). `gaussianKl` and `klPenalty` return one summed KL; no option clamps each
  latent dimension's batch-mean KL from below (Kingma et al. 2016), and no helper reports the KL per dimension, which is
  the standard diagnostic for collapsed units. Sketch:

  ```ts
  gaussianKl(mean, logVariance, { reduction, perDimension?: boolean })   // [k] batch-mean KL per latent dimension
  freeBitsKl(mean, logVariance, { tau: number, groups?: number[][] })  // Σ_j max(τ, KL_j), differentiable
  ```

- **Bayes-optimal denoiser of a Gaussian mixture** (used by regularised-autoencoders/DenoisingField.tsx; stand-in
  `optimalDenoiser` in `autoencoders/_shared/denoising.ts`, composed from `gaussianMixtureTruth` responsibilities
  and `eigh`). `GaussianMixtureTruth` gives the score and the responsibilities but not the posterior mean
  E[x₀ | x_t] (Tweedie) or its Jacobian Cov[x₀ | x_t] / σ², which is the exact optimal denoising autoencoder and the
  optimal x₀-prediction of a diffusion model. Sketch, as methods of the truth:

  ```ts
  posteriorMean(x: TensorLike, schedule: NoiseSchedule, t: number | readonly number[]): Value          // [N, d]
  posteriorCovariance(x: TensorLike, schedule: NoiseSchedule, t: number | readonly number[]): Value    // [N, d, d]
  ```

### architecture-families-1 (2026-12-06)

- **Adaptive computation time** (used by looped-and-universal-transformers/HaltingSteps.tsx; stand-in
  `adaptiveHalting` in `architecture-families/_shared/adaptive-halting.ts`). No engine function turns per-step
  halting probabilities into ACT's step counts, remainders, step weights and ponder cost (Graves 2016), and no layer
  wraps a recurrent cell or a transformer block with a halting unit. Sketch:

  ```ts
  adaptiveHalting(h: TensorLike /* [n, maxSteps] */, { epsilon = 0.01, maxSteps }): {
    steps: number[]; remainders: number[]; weights: number[][]; ponder: number[]   // ponder = N + R per position
  }
  blocks.AdaptiveDepth(block: Module, { maxSteps, epsilon = 0.01, timePenalty, timestepEmbedding = true, key })
  // forward returns the halting-weighted state and the ponder cost as an auxiliary loss
  ```

- **Weight-tied (looped) transformer stack** (used by looped-and-universal-transformers/TiedDepth.tsx as arithmetic
  only, via `training-and-analysis/_shared/transformer-cost.ts`). `blocks.TransformerLM` builds `L` independent
  blocks; no option applies one block `T` times or shares parameters across layers (universal transformer, ALBERT,
  looped LMs). Sketch: `blocks.TransformerLM(V, d, L, heads, { tied?: boolean | number /* blocks per group */,
loops?: number, stepEmbedding?: boolean })`, with `loops` changeable at inference, and
  `transformerCost({ ..., tied, loops })` reporting parameters and FLOPs separately.

- **Perceiver encoder / latent cross-attention** (used by perceiver-and-latent-bottlenecks/LatentCost.tsx as arithmetic;
  stand-in `architecture-families/_shared/latent-attention-cost.ts`). No block cross-attends from a learned latent
  array to an input of arbitrary length. Sketch:

  ```ts
  blocks.PerceiverEncoder(inputDim, { latents: M, width, crossAttends: C, latentLayers: S, heads, shareWeights, key })
  blocks.PerceiverDecoder(width, { queryDim, outputDim, heads, key }) // Perceiver IO output queries
  attentionScores({ kind: 'self' | 'cross' | 'perceiver', n, latents, crossAttends, latentLayers }) // cost counts
  ```

- **Synthetic algorithmic sequence tasks** (used by expressivity-of-transformers/ParityScratchpad.tsx; stand-in the
  string builders in `architecture-families/_shared/parity.ts`). `omai-engine/data` has no generator for parity,
  running parity with a scratchpad, permutation composition or other formal-language tasks used in expressivity and
  length-generalisation studies. Sketch:

  ```ts
  sequenceTask('parity' | 'majority' | 'dyck' | 'permutation-composition' | 'addition', {
    length: number | [min, max], count, scratchpad?: boolean, key
  }): { inputs: number[][]; targets: number[][]; vocabulary: string[]; answerIndex: number[] }
  ```

- **Masked-LM pre-training helper** (used by encoder-only-transformers/MaskedFill.tsx; stand-in `wordFill` in
  `architecture-families/_shared/word-fill.ts`, which composes `maskTokens`, `crossEntropy` with `ignoreIndex`
  and `fit`). An objective that draws a fresh BERT mask per batch inside `fit`, and a top-k fill-in read-out, would
  replace the hand-made masked targets. Sketch: `maskedLanguageModelling({ rate = 0.15, maskId, vocabulary, key })` as
  a `fit` objective, and `fillMask(model, ids, positions, { k })` returning the top-k tokens and probabilities.

### generative-adversarial-networks-1 (2026-12-06)

Sub-chapter `part-6-neural-architectures/generative-models/generative-adversarial-networks`. `ganAlgorithm` covers the
unconditional game with the WGAN-GP penalty; everything else is composed on `alternatingAlgorithm` in
`generative-adversarial-networks/_shared/gan-runs.ts` (stand-ins named below).

- [ ] **Zero-centred penalties in `ganAlgorithm`.** `ganAlgorithm({ ..., r1?: number /* gamma on real */, r2?: number
/* gamma on generated */, regulariseEvery?: number /* lazy R1, StyleGAN2 */ })`, using `losses.r1Penalty`, and
      `gan/r1` on the tape. Used by StabiliserRing.tsx (stabilising-generative-adversarial-network-training). Stand-in:
      `stabiliserRun`.
- [ ] **Conditional GANs.** `ganAlgorithm({ ..., sampleReal: (n, key) => ({ x, y }), classes: K, conditioning:
'concatenate' | 'projection' | 'auxiliary', sampleLabels?: (n, key) => Value })`: the generator gets
      `[z, onehot(y)]` (or an embedding), the discriminator a concatenated label, a projection head
      `psi(phi(x)) + e_y . phi(x)` or an AC-GAN classifier head with its cross-entropy terms; tracks per-class samples.
      Used by ConditionalRing.tsx (conditional-generative-adversarial-network). Stand-in: `conditionalRun`.
- [ ] **CycleGAN.** `cycleGanAlgorithm({ generatorAB, generatorBA, discriminatorA, discriminatorB, sampleA, sampleB,
cycleWeight = 10, identityWeight = 0, objective = 'least-squares', historySize = 50, optimizers })` returning the
      four-player alternating algorithm with the cycle errors on the tape. Used by CycleMaps.tsx
      (adversarial-image-to-image-translation). Stand-in: `cycleRun`.
- [ ] **Critic-only fit.** `fitCritic(critic, real, fake, { objective, gradientPenalty, steps, optimizer })` (a GAN round
      with the generator frozen), returning the critic and its estimate trace; with `emd` on the same samples it gives the
      WGAN figure's estimate-against-exact comparison. Used by CriticFit.tsx (wasserstein-gan). Stand-in: `criticFit`.
- [ ] **Dirac GAN dynamics** (optional, small). `diracGan({ objective, r1, rate, order: 'simultaneous' | 'alternating',
start, steps })` => `{ theta, psi }` and its vector field, the two-parameter test game of Mescheder et al. (2018).
      Used by DiracDynamics.tsx. Stand-in: `generative-adversarial-networks/_shared/dirac-gan.ts` (engine losses and
      `grad`).
- Toy style-based generator for StyleMixing.tsx (stylegan): `_shared/style-toy.ts` composes `mlp` and `Linear`
  into an untrained mapping network and per-group affine styles; figure-specific, no engine request. A modulated
  convolution (`ModulatedConv2d(in, out, k, { styleDim, demodulate })`) would serve a real StyleGAN2 block later.

### language-model-agents-1 (2026-12-06)

Figures of `function-calling-and-structured-outputs`, `tool-use-and-agents`, `agent-memory-and-planning` and
`multi-agent-language-model-systems`.

- [ ] **JSON Schema to token automaton.** `jsonSchemaAutomaton(schema: JsonSchema, vocabulary: readonly string[],
options?: { keyOrder?: 'schema' | 'any'; whitespace?: 'none' | 'single' }): TokenAutomaton<unknown>` in
      `omai-engine/nn` (decoding constraints): compile the object/string/enum/number/array/required/additionalProperties
      subset of JSON Schema into an automaton over the token strings of a vocabulary, so `automatonConstraint` masks a
      model to the schema (the `grammarMask` item of the spec, for JSON). Beside it `validateJsonSchema(value, schema):
{ valid: boolean; errors: string[] }` for the host-side check of a parsed call. Used by FunctionCallTrace.tsx.
      Stand-in: `callAutomaton` (hand-written for one schema over 15 whole-piece tokens) and `checkArguments` in
      `content/notes/part-6-neural-architectures/large-language-models/language-model-agents/_shared/weather-call.ts`.
- [ ] **`majorityVoteAccuracy`** (reasoning-and-test-time-compute-1 above): second user, the two-answer case with
      ties split evenly. TeamScaling.tsx computes it from `binomial(n, p).prob`. Stand-in: `majorityAccuracy` in
      `language-model-agents/_shared/multi-agent-model.ts`.
- No gap: `agent-reliability.ts` (per-step success with check-and-retry), `context-budget.ts` (four context
  strategies over a task) and the rest of `multi-agent-model.ts` are figure-specific models.

### autoregressive-generative-models-1 (2026-12-06)

Figures of `neural-autoregressive-density-estimators`, `pixelcnn-and-masked-convolution`,
`autoregressive-image-generation-over-tokens`, `masked-generative-image-transformers` and the chapter index
`autoregressive-generative-models`. Stand-ins live in
`content/notes/part-6-neural-architectures/generative-models/autoregressive-generative-models/_shared/`.

- [ ] **`madeMasks` orderings and degrees.** `bijectors.madeMasks(d, hidden, options?: { ordering?: 'natural' |
'reversed' | 'random' | readonly number[]; degrees?: 'cyclic' | 'random'; key?: Key })` =>
      `{ masks: Tensor[]; inputDegrees: number[]; hiddenDegrees: number[][] }` in `omai-engine/dists`: today only natural
      order with cyclic degrees exists, and the degrees are not returned. Random degrees are drawn from [min of the layer
      below, d − 1] (Germain et al. 2015); connectivity-agnostic training draws a new set per minibatch. Used by
      MadeConnectivity.tsx. Stand-in: `madeConnectivity` in `_shared/made.ts` (engine `madeMasks` for natural/cyclic,
      the same rule from degrees otherwise, `randint` for random degrees).
- [ ] **Masked 2-D convolution.** `pixelCnnMask(k: number, type: 'A' | 'B', options?: { channels?: number; groups?:
3 })` => `Tensor` [Cout, Cin, k, k] and a layer `MaskedConv2d(in, out, k, { type })` in `omai-engine/nn`, with
      the colour-group rule (R before G before B at the centre), plus `gatedPixelCnnKernels(k, type)` => `{ vertical,
horizontal, shiftDown }`. Used by MaskedReceptiveField.tsx. Stand-in: `rasterMask`, `gatedKernels`,
      `pixelStack` and `dependencyField` in `_shared/masked-convolution.ts` (engine `conv2d` and
      `effectiveReceptiveField`; single channel, no colour groups).
- [ ] **Masked-token parallel decoder.** `maskedDecode(predict: (tokens: Int32Array, masked: boolean[]) =>
number[][], { length, rounds, schedule: 'cosine' | 'linear' | 'square' | 'cube' | ((r: number) => number),
selection: 'confidence' | 'random', temperature, key })` => `{ rounds: { tokens, fixed, confidence }[] }` and
      `maskSchedule(schedule, n, rounds)` => masked count per round (⌈γ(t/T)·n⌉, falling by at least one per round) in
      `omai-engine/nn` (decoding). Second user of diffusion-models-1's masked-diffusion sampler item; the same loop with
      random selection is absorbing-state discrete diffusion. Used by ParallelDecoding.tsx. Stand-in: `maskGitDecode`,
      `maskedAfterRounds` and `maskRatio` in `_shared/image-tokens.ts`.
- No gap: `tokenSet` (k-means patch codebook over shape images with `kMeans` and `vectorQuantise`), `pairModel`,
  `predictToken` and `sampleRaster` (a neighbour-table stand-in for the transformer prior) in
  `_shared/image-tokens.ts`, and the chart helpers in `_shared/grid-chart.ts` and `_shared/token-panels.ts`, are
  figure-specific.

### vanilla-transformer-1 (2026-12-06)

Figures of `encoder-decoder-cross-attention` (CrossAttentionMap.tsx) and
`attention-as-kernel-smoothing-and-associative-memory` (AttentionSmoother.tsx).

- No gap: `_shared/translation-attention.ts` (hand-built meaning vectors and position codes for three sentence pairs,
  weights from engine `attention` with a padding mask and `sinusoidalPositions`) and `_shared/kernel-attention.ts`
  (engine `attention` with and without the key-norm bias, engine `nadarayaWatson`) are figure-specific compositions.

### interpreting-transformers-2 (2026-12-06)

Figures of `logit-lens` (LensMap.tsx) and `circuit-tracing-with-transcoders` (CircuitGraph.tsx).

- [ ] **Transcoders.** `transcoderAlgorithm(inputs: TensorLike /* [n, d] MLP inputs */, outputs: TensorLike /* [n, d]
MLP outputs */, { features, sparsity: 'l1' | 'topk' | 'jumprelu', l1Coefficient?, k?, learningRate?, batchSize?,
steps? }): Algorithm<TranscoderState, TranscoderPath>` in `omai-engine/explain`, beside `saeAlgorithm`: the same
      encoder, decoder and sparsity options, but the loss is `|MLP(x) - (W_dec f(x) + b_dec)|²` plus the penalty, so the
      target differs from the input (Dunefsky et al. 2024). A cross-layer variant
      `crossLayerTranscoderAlgorithm(inputs: TensorLike[] /* per layer */, outputs: TensorLike[], options)` whose
      layer-l features write to every later layer's MLP output through separate decoders (Ameisen et al. 2025). Useful
      helper: `collectMlpActivations(model: ResidualModel, corpus, layer): { inputs, outputs }` (needs the MLP input,
      the normalised `layer<i>.mid`, as a site). Used by CircuitGraph.tsx, whose transcoders are planted by hand for now.
- [ ] **Attribution graphs.** `attributionGraph(model: ResidualModel, transcoders: TranscoderParams[], tokens, {
outputs?: number[] /* logits to explain, default those covering 95% of the mass */ }): { nodes: { id, kind:
'embedding' | 'feature' | 'error' | 'logit', layer, position, activation }[], edges: { from, to, weight }[] }` in
      `omai-engine/explain`: the local replacement model of one prompt (transcoders for the MLPs, attention patterns
      and normalisation denominators frozen, error nodes for the residual of each MLP), with edge weights
      `a_s · (d_s · J · e_t)` through the residual stream and frozen attention OV circuits. Plus
      `pruneAttributionGraph(graph, { nodeThreshold, edgeThreshold })`: unsigned adjacency normalised by each node's
      input, indirect influence `(I - A)^-1 - I`, logit influence weighted by output probability, nodes and edges kept
      up to a cumulative-influence threshold. Used by CircuitGraph.tsx. Stand-in: `attributionGraph` and `pruneGraph`
      in `content/notes/part-6-neural-architectures/transformers/interpreting-transformers/_shared/attribution.ts`
      (one position, two planted transcoders, edges through the residual stream only, pruning by each edge's share of its
      target's input).
- No gap: `_shared/lens.ts` (a three-block `TransformerLM` trained with `fit` on Fibonacci sequences modulo 5,
  read with the engine's `logitLens`, `tunedLensAlgorithm` and `lensDivergence`) is figure-specific. Training
  speed is the `TransformerLM` item of interpreting-transformers-1: 200 steps of width 16, three blocks, batch 16
  and length 12 take about 1.3 s in Node, and the tuned lens 100 more steps take 0.3 s.

### positional-encodings-1 (2026-12-06)

Sub-chapter `part-6-neural-architectures/transformers/positional-encodings`. `attention` (causal and full),
`LearnedPositionalEmbedding`, `Embedding`, `blocks.TransformerBlock` with `rope: false`, `Linear`, `normalize`,
`valueAndGrad` with `adam`, `nurseryRhymes` and the seeded samplers covered the general work. Two general methods are
missing; the stand-in lives in `positional-encodings/_shared/`.

- **Rotary scaling options in `rotaryAngles`** (used by long-context-methods/RopeScaling.tsx; stand-in
  `_shared/rope-scaling.ts`: `scaledThetas`, `ntkBase`, `yarnRamp`, `yarnLogitScale`). `rotaryAngles` has linear
  position interpolation (`scale`) only. NTK-aware scaling (base b s^(d/(d-2))), YaRN's NTK-by-parts ramp over the
  rotations per pair within the original length, with its attention temperature, and Llama 3.1's low/high-frequency
  rule are what models ship with (Hugging Face `rope_scaling` types `linear`, `dynamic`, `yarn`, `llama3`). Sketch:

  ```ts
  rotaryFrequencies(dim, { base = 10000, scaling?: { kind: 'linear' | 'ntk' | 'yarn' | 'llama3', factor: number,
    originalLength?: number, alpha?: number /* yarn beta_slow, default 1 */, beta?: number /* default 32 */,
    lowFreqFactor?: number, highFreqFactor?: number } }): Float64Array     // theta'_i, i < dim / 2
  rotaryAngles(length, dim, { ..., scaling })                             // same option, angles from the scaled theta'
  yarnAttentionScale(factor): number                                      // (0.1 ln s + 1)^2, the logit multiplier
  ```

- **Position scheme of `blocks.TransformerLM`** (no site user forced it; learned-absolute-position-embeddings composes
  `Embedding` + `LearnedPositionalEmbedding` + `TransformerBlock({ rope: false })` + `Linear` in
  `_shared/learned-positions.ts` and trains it with `valueAndGrad`). A `positions` option would let the position notes
  train each scheme with `fit` and compare them on one task. Sketch:
  `new blocks.TransformerLM(vocab, dim, layers, heads, { positions: 'rope' | 'learned' | 'sinusoidal' | 'alibi' | 'none',
maxLength?: number })`, with the learned table at `params.pos.weight`.

### reasoning-and-test-time-compute-2 (2026-12-06)

Figure of `controlling-reasoning-length` (LengthBudget.tsx).

- [ ] **Limited and partial expectations of a distribution** (minor). `partialMean(dist, b): Value` returning
      E[X · 1(X ≤ b)], and `limitedMean(dist, b): Value` returning E[min(X, b)] = partialMean + b · sf(b), in
      `omai-engine/dists`, closed form where the family has one (log-normal: E[X] Φ((ln b − μ − σ²)/σ); normal, gamma,
      exponential, Weibull likewise) and quadrature of the survival function otherwise. Used for the mean thinking tokens
      under a cap. Stand-in: `cappedTokens` in
      `content/notes/part-6-neural-architectures/large-language-models/reasoning-and-test-time-compute/_shared/reasoning-length.ts`
      (composed from `logNormal(...).cdf`, `.sf` and `.mean`).

### training-1 (2026-12-06)

- [ ] **`muon` and `newtonSchulzOrthogonalise`**: the sketch under transformer-optimisers above now has site users:
      shampoo-and-muon/NewtonSchulz.tsx and MatrixOptimisers.tsx. Stand-in: `newtonSchulzOrthogonalise`, `nsPolynomial`
      and `muon` in `content/notes/part-6-neural-architectures/feedforward-networks/training/_shared/muon.ts`. Please
      also accept the polynomial, so the classical cubic can be compared with the tuned quintic:

  ```ts
  newtonSchulzOrthogonalise(m: Value /* [A, B] */, steps = 5, coefficients: [a, b, c] = [3.4445, -4.775, 2.0315]): Value
  muon({ learningRate, momentum = 0.95, nesterov = true, nsSteps = 5, coefficients?, weightDecay = 0, scale? }): GradientTransformation
  ```

- [ ] **Mixup of a feature matrix.** `withMixup`/`withCutmix` mix images only. Sketch, in `omai-engine/data` (or as a
      batch transform usable inside a `fit` objective):

  ```ts
  mixupBatch(key: Key, x: Value /* [n, d] */, y: Value /* [n] int */, classes: number, alpha: number):
    { x: Value; y: Value /* [n, classes] soft */; lambda: Value /* [n, 1] */; partner: Value /* [n] */ }
  ```

  Used by mixup-and-cutmix/MixupBoundary.tsx through mixup-run.stage.ts. Stand-in: `mixupBatch` in
  `.../feedforward-networks/training/_shared/mixup-run.ts`.

- [ ] **Training a mode-connecting curve.** `bezierSlice` evaluates a quadratic Bézier path but nothing fits its control
      point. Sketch, in `omai-engine/optim` beside the landscape tools (Garipov et al. 2018):

  ```ts
  fitBezierCurve(loss: LossFunction, a: ParamTree, b: ParamTree,
    { steps, optimizer = adam({ learningRate: 0.01 }), key, init?: ParamTree /* default (a + b) / 2 */ }): ParamTree
  ```

  Used by loss-landscape-and-mode-connectivity/ModeConnectivity.tsx through landscape-run.stage.ts. Stand-in:
  `fitBezierCurve` in `.../feedforward-networks/training/_shared/landscape-run.ts`.

### robust-and-quantile-regression-1 (2026-12-11)

Figures of the robust and quantile regression sub-chapter
(`content/notes/part-5-learning-paradigms/supervised-learning/regression/robust-and-quantile-regression/`). The
engine's `huber`, `theilSen`, `quantileRegression`/`quantileRegressor`, `heteroscedasticRegressor`,
`conformalizedQuantileRegressor`, `gradientBoostingRegressor({ loss: 'quantile' })` and `meanPinballLoss` are used as
they are; three general methods are composed in `_shared/`.

- [ ] **Robust linear model with redescending norms** (statsmodels' `RLM`). `mEstimateLocation` has Huber and Tukey
      norms for a location only; `linear.huber` has Huber's proposal 2 only. Sketch, in `omai-engine/linear`:

  ```ts
  robustLinearModel({ norm: 'huber' | 'tukey' | 'hampel' | 'andrews' | 'cauchy', c?: number /* 1.345, 4.685, … */,
    scale: 'mad' | 'fixed' | 'huber2', scaleValue?: number, start?: 'ols' | 'lad' | number[], maxIter, tol }):
    IterativeEstimator<…, { coef, intercept, scale, weights: number[], iterations, converged }>
  ```

  One IRLS step per session step (logging the weights) would let a Player scrub the reweighting. Used by
  m-estimators-and-huber-regression/HuberFit.tsx. Stand-in: `biweightLine` in `_shared/robust.ts`.

- [ ] **Least trimmed squares (FAST-LTS)** (Rousseeuw and Van Driessen 2006). Sketch, in `omai-engine/linear` beside
      `minCovDet`, whose concentration steps it shares:

  ```ts
  leastTrimmedSquares({ h?: number /* default floor((n + p + 1) / 2) */, starts = 500, cSteps = 20,
    reweight?: { cutoff: 2.5 } }).fit(data, { key }): { coef, intercept, subset: number[], objective, scale }
  ltsAlgorithm(design, options, key): Algorithm<{ coef, intercept, subset, objective }>   // one C-step per step
  ```

  Least median of squares, S- and MM-estimators (`mmEstimator({ efficiency: 0.95 })`, LTS or S start then a
  biweight M-step) would complete the high-breakdown family. Used by high-breakdown-regression/BreakdownRace.tsx.
  Stand-in: `ltsLine`, `concentrationStep` and `reweightedLine` in `_shared/robust.ts`.

- [ ] **Quantile regression forest** (Meinshausen 2006). The fitted forest has `apply` (leaf indices) and `learn` has
      `weightedQuantile`; the co-membership weights are missing. Sketch, in `omai-engine/ensembles`:

  ```ts
  forestWeights(forest, xTrain, xNew): Float64Array[]                   // rows sum to 1
  quantileForest(hyper: RandomForestHyper).fit(data, { key }).predictQuantiles(x, levels: number[]): Tensor  // [m, levels]
  ```

  Used by quantile-regression-forests-and-gradient-boosting/TreeQuantileBands.tsx through
  `_shared/quantile-studies.stage.ts`. Stand-in: `forestWeights` and `forestQuantiles` in `_shared/quantile-forest.ts`.

### linear-1 (2026-12-11)

Figures of the linear regression sub-chapter
(`content/notes/part-5-learning-paradigms/supervised-learning/regression/linear/`). The engine's `qr`,
`solveTriangular`, `lstsq`, `ridgeLoo`, `ridgePath`, `ridgeDegreesOfFreedom`, `groupLassoPath`,
`groupLassoAlphaMax`, `lassoPath`, `larsPath`, `pca`, `plsRegression`, the proximal operators (`proxL1`,
`proxHardThreshold`, `proxScad`, `proxMcp`), `logNdtr`, `normalLogPdf`, `trapezoid` and `jamesStein` are used as
they are; two general methods are composed in `_shared/`.

- [ ] **Adaptive lasso and per-feature penalty factors** (Zou 2006; glmnet's `penalty.factor`). No lasso or
      elastic-net solver accepts a weight per coefficient, so the adaptive lasso is fitted by rescaling columns. Sketch, in
      `omai-engine/linear`:

  ```ts
  // option on linearModel, enetPath, lassoPath and larsPath:
  { penaltyFactor?: number[] /* [d], ≥ 0; 0 leaves a coefficient unpenalised */ }
  adaptiveLasso({ nu = 1, initial: 'ols' | 'ridge' | number[], ridgeAlpha?: number, alpha?: number }):
    Estimator<…, { coef, intercept, weights: number[], initial: number[] }>
  adaptiveLassoPath(data, { nu, initial, nAlphas }): { alphas, coefs: number[][] /* [d][alphas] */ }
  relaxedLasso({ alpha, phi /* [0, 1] */ })        // lasso selection, refit on the support with phi * alpha
  ```

  Used by adaptive-lasso-and-sparse-recovery/SupportRecovery.tsx through `recovery.stage.ts`. Stand-in:
  `adaptiveLassoPath` in `_shared/adaptiveLasso.ts` (least squares on centred data, rescale, `larsPath`, rescale
  back).

- [ ] **Normal-means posterior means under sparse priors** (shrinkage profiles). `jamesStein` covers the Gaussian
      prior with an estimated variance; the posterior mean and inclusion probability under the Laplace, horseshoe and
      spike-and-slab priors are missing. Sketch, in `omai-engine/stats` beside `jamesStein`:

  ```ts
  normalMeansPosterior(y: TensorLike, prior:
    | { kind: 'gaussian', tau: number }
    | { kind: 'laplace', scale: number }                 // closed form via logNdtr
    | { kind: 'horseshoe', tau: number, grid?: number }  // quadrature over log lambda
    | { kind: 'spikeSlab', inclusion: number, slab: number },
    noise = 1): { mean: Tensor, inclusion?: Tensor, variance?: Tensor }
  ```

  Used by sparse-bayesian-priors/ShrinkageProfiles.tsx. Stand-in: `gaussianMean`, `laplaceMean`, `horseshoeMean` and
  `spikeSlab` in `_shared/shrinkage.ts`.

- [ ] **Penalised SGD regressor** (scikit-learn's `SGDRegressor`). Already composed as `sgdRun` in
      `_shared/diabetes.ts` before this batch; recorded here so it is not lost. Sketch: `sgdRegressor({ loss: 'squared' |
'huber' | 'epsilon', penalty: 'l2' | 'l1' | 'elasticnet', alpha, l1Ratio, learningRate: 'constant' | 'invscaling' |
'optimal', eta0, epochs })` as an `IterativeEstimator` whose steps are epochs.

### generalised-linear-models-1

The GLM chapter now runs on `fitLinear` (IRLS path and `start`), `linearModelDefaults`, `familyOf`, `designOf`,
`designPredictor`, `glmCovariance`, `leverage`, `olsSummary`, `curveOf`, the `families` namespace (link inverses,
`irlsWeights`, `devianceResiduals`, `logLikelihood`, `distribution`, `tweedieDistribution`), `chi2`, `ndtri`,
`minimizeScalar`, `kFold`, `poissonEach`, `gammaVariates`, `glmCurve` and `bikeSharingDaily`. The hand-written links,
variance functions, 2×2 IRLS and samplers of `_shared/glm.ts` are gone. Five general methods are composed in `_shared/`.

- [ ] **Offset in GLM fits.** `linearModel` has no offset, so exposure enters as the response `y / t` with sample
      weights `t` (same likelihood and information for the log link only). Sketch, in `omai-engine/linear`:

  ```ts
  // option on linearModel / fitLinear (GLM families) and on predict:
  { offset?: TensorLike /* [n], added to eta; predict takes its own offset */ }
  ```

  Used by poisson-regression/ExposureOffset.tsx and the Tweedie study. Stand-in: `poissonWithExposure` in
  `_shared/counts.ts` and the weighted rate fit in `_shared/tweedie.ts`.

- [ ] **Standard errors for weighted GLM fits.** With `sampleWeight`, the coefficient table of `linearModel` has no
      standard errors (`se: []`). Fix: the table should use `glmCovariance(design, priorWeights * irlsWeights, scale)`.
      Stand-in: `glmFit` in `_shared/glm.ts` calls `glmCovariance` itself.
- [ ] **Negative binomial regression with estimated α, and an overdispersion test.** The NB family takes a fixed
      `nbAlpha`. Sketch, in `omai-engine/linear`:

  ```ts
  negativeBinomialRegression({ alpha?: number | 'mle', link: 'log', offset? }):
    Estimator<…, { coef, intercept, alpha, alphaSe, logLik, lrPoisson: { statistic, p } }>
  overdispersionTest(y, mu, { alternative: 'nb2' | 'nb1' }): { alpha, statistic, p }  // Cameron–Trivedi regression
  ```

  Used by negative-binomial-and-overdispersion/VarianceFunction.tsx. Stand-in: `negativeBinomialRegression` (profile
  likelihood over log α with `minimizeScalar`) and `cameronTrivediTest` (`olsSummary` without intercept) in
  `_shared/counts.ts`.

- [ ] **GLM residuals and influence.** `devianceResiduals` exists per family; Pearson residuals, randomised quantile
      residuals and GLM Cook's distance do not. Sketch, in `omai-engine/linear`:

  ```ts
  glmResiduals(fit, data, { kind: 'response' | 'pearson' | 'deviance' | 'quantile', key? /* quantile draws */ }): Tensor
  glmInfluence(fit, data): { leverage: Tensor, cooks: Tensor, standardised: Tensor }  // one-step (Pregibon 1981)
  ```

  Used by deviance-and-generalised-linear-model-diagnostics/ResidualPanels.tsx. Stand-in: `glmResiduals` and
  `glmInfluence` in `_shared/diagnostics.ts` (`law.cdf`, `ndtri`, weighted `leverage`).

- [ ] **Elastic-net path for GLM families with cross-validated deviance** (glmnet). `enetPath` and `lassoPath` are
      least squares only. Sketch, in `omai-engine/linear`:

  ```ts
  glmPath(data, { family, link?, l1Ratio, nAlphas = 100, alphaMinRatio = 1e-3, standardise = true }):
    { alphas: number[], coefs: number[][] /* [p][alphas] */, intercepts: number[], deviance: number[] }
  cvGlmPath(data, { ...glmPath options, folds, key }): { alphas, cvMean, cvSe, best, oneSe }
  ```

  Used by regularised-generalised-linear-models/GlmLassoPath.tsx through `_shared/glm-path.stage.ts`. Stand-in:
  `glmPath` and `regularisedStudy` in `_shared/glm-path.ts` (warm-started `fitLinear` over an α grid, `kFold`,
  held-out deviance).

### kernel-methods-1 (2026-12-11)

- **`nystroem` landmark sampling.** `nystroem(kernel, x, { nComponents, key })` draws landmarks uniformly, and
  `{ indices }` takes them from the caller. Sketch: `nystroem(kernel, x, { nComponents, key, sampling: 'uniform' |
'ridge-leverage' | 'recursive-leverage' | 'kmeans', lambda? })`. `'ridge-leverage'` samples without replacement with
  probability proportional to `diag K (K + λI)⁻¹` (Alaoui and Mahoney 2015). `'recursive-leverage'` estimates those
  scores without the full Gram matrix (Musco and Musco 2017). `'kmeans'` uses the centroids (Zhang, Tsang and Kwok
  2008). Return the chosen `componentIndices` as now. Used by kernel-approximation/KernelApproximation.tsx through
  `kernel-approximation/approximation.stage.ts`. Stand-in: `leverageLandmarks` in `_shared/kernelApproximation.ts`
  (`hatDiagonal` scores, `choice` with weights, then `nystroem({ indices })`).
- **`smoAlgorithm` tie-breaking and bias trace.** The engine's SMO breaks ties in the maximal-violating-pair rule
  differently from Platt's lower-index convention and records no per-step bias. Sketch: `smoAlgorithm(problem, {
selection, tieBreak: 'lowest-index' | 'highest-index' })`, with `rho` (or Platt's `b`) in each state. Used by
  solving-support-vector-machines (SmoStepper's six-point table). Stand-in: the hand-written `smo` in
  `solving-support-vector-machines/solver.ts`.

### multilabel-and-multioutput-1 (2026-12-11)

- [ ] **Ensemble of classifier chains.** `classifierChain` fits one order; there is no ensemble over orders. Sketch, in
      `omai-engine/learn`:

  ```ts
  ensembleOfChains(base, { orders?: number[][], nChains?: number, key? /* random orders */ }):
    Estimator<{ x, y }> // predictProba = mean of the chains' predictProba; predict = predictProba >= threshold (0.5)
  ```

  Used by binary-relevance-and-classifier-chains/ChainOrder.tsx through `chains.stage.ts`. Stand-in:
  `ensembleOfChains` and `permutations` in `_shared/reductions.ts` (one `classifierChain` per order, averaged).

- [ ] **RAkEL (random k-labelsets).** `labelPowerset` covers the whole label set only. Sketch, in `omai-engine/learn`:

  ```ts
  rakel(base, { k = 3, nSets = 2 * labels, sets?: number[][], key, threshold = 0.5 }): Estimator<{ x, y }>
  // one labelPowerset per subset; predictProba[l] = share of the subsets containing l that predict it
  ```

  Draw subsets so that every label is covered (cut a stream of permutations). Used by
  label-powerset-and-label-correlation/PowersetCombinations.tsx through `powerset.stage.ts`. Stand-in: `labelsets`
  and `rakel` in `_shared/reductions.ts`. Pruned sets (`labelPowerset(base, { minCount, reintroduce })`, Read et al. 2008) would sit next to it.

- [ ] **ML-kNN.** Sketch, in `omai-engine/learn`:

  ```ts
  mlKnn({ k = 10, smoothing = 1, metric? }): Estimator<{ x, y }>
  // params: prior [L], present [L][k+1], absent [L][k+1], posterior [L][k+1]; predictProba = posterior at the count
  ```

  Leave-one-out neighbour counts on the training rows (`kNearest(..., { excludeSelf: true })`). Used by
  algorithm-adaptation-for-multilabel-learning/MlKnnPosterior.tsx through `mlknn.stage.ts`. Stand-in: `fitMlKnn`
  and `mlKnnPosterior` in `_shared/ml-knn.ts`.

- [ ] **Label trees with beam search (Parabel-style).** Sketch, in `omai-engine/learn` (or `numerics/spatial` for the
      index part):

  ```ts
  labelTree(labelVectors: TensorLike /* [L, d] */, { leafSize = 100, key }): { nodes: { centre, children, labels }[] }
  // balanced recursive 2-means: kMeans with 2 centres, then cut at the median of (dist0 - dist1)
  beamSearch(tree, query, { beam, k, score?: (node | label) => number }): { top: number[], scored: number }
  ```

  A full `parabel(base, { leafSize, beam })` estimator would add node and leaf classifiers on top. Used by
  extreme-multilabel-classification/LabelTreeBeam.tsx through `tree.stage.ts`. Stand-in: `labelTree`,
  `beamSearch` and `exhaustiveTop` in `_shared/label-tree.ts` (omai `kMeans`).

- [ ] **Propensity-scored precision at k.** `precisionAtK` and `ndcgScore` exist; the propensity-scored versions used
      in extreme classification do not. Sketch, in `omai-engine/metrics`: `propensityScoredPrecisionAtK(yTrue, scores, {
k, propensities })` and `jainPropensities(labelCounts, { n, a = 0.55, b = 1.5 })` (Jain, Prabhu and Varma 2016).
      Mentioned in extreme-multilabel-classification (no figure uses it yet).

### trees-and-ensembles-1 (2026-12-11)

- [ ] **Linear staged predictions for gradient boosting.** `stagedDecisionFunction` (and `stagedPredict`) of the
      boosting estimators cost time quadratic in the number of stages: about 1.25 s for 100 rows by 400 stages, where an
      accumulating pass takes milliseconds. Sketch: keep the signature, accumulate `init + ν Σ treeOutputs(stage, x)` one
      stage at a time and yield (or return) each running sum. Stand-in: `stagedRaw(params, x)` in
      `trees-and-ensembles/_shared/staged.ts`, used by BoostingStages, TuningCurves and the second-order study.
- [ ] **Second-order split scan.** Sketch, in `omai-engine/trees` (or `ensembles`):

  ```ts
  newtonSplitScan(x: readonly number[], g: readonly number[], h: readonly number[], { lambda = 1, gamma = 0, minChildWeight = 0 }):
    { thresholds: number[], gain: number[], left: { G, H }[], right: { G, H }[], best?: { threshold, gain } }
  // gain = ½[G_L²/(H_L+λ) + G_R²/(H_R+λ) − G²/(H+λ)] − γ; NaN where a child's H < minChildWeight
  ```

  The engine's `leaves: 'newton'` sets leaf values from g and h but the split search, gain and hessian constraint are
  not exposed. Used by second-order-boosting/NewtonSplit.tsx. Stand-in: `newtonSplitScan`, `newtonGain`,
  `sideSums` and `newtonLeaf` in `_shared/second-order.ts`. Exposing each loss's per-row gradient and Hessian
  (the internal loss spec) would let notes avoid autodiff for them.

- [ ] **Gradient histograms.** `binFeatures` gives bin edges and codes; the per-bin sums of g and h (and counts) that
      histogram boosting scans, and the parent − sibling subtraction, are internal. Sketch:
      `gradientHistogram(codes, g, h, { maxBins }): { G: Float64Array[], H: Float64Array[], count: Int32Array[] }` and
      `histogramSplits(hist, { lambda }): { feature, bin, gain }[]`. Used by
      histogram-gradient-boosting/HistogramSplits.tsx through `_shared/histogram.stage.ts`. Stand-in:
      `gradientHistogram` and `histogramSplitScan` in `_shared/histogram.ts`.
- [ ] **Surrogate splits.** `searchSplits` routes missing values by a learnt direction (and tries the
      missing-against-present split); CART's surrogate splits are absent. Sketch, in `omai-engine/trees`:

  ```ts
  surrogateSplits(problem, rows, primary: { feature, threshold, categories? }, { maxSurrogates = 5 }):
    { feature, threshold, flip: boolean, agreement: number }[]   // only those beating the majority rule
  ```

  with a `missing: 'direction' | 'surrogate'` option on the tree growers. Used by
  missing-values-and-categorical-splits-in-trees/MissingSplits.tsx. Stand-in: `surrogateSplit` in
  `_shared/missing.ts` (one surrogate feature, sweep by agreement).

- [ ] **Forest weights and proximities.** Sketch, in `omai-engine/ensembles`:
      `forestWeights(fitted, query, { trees? }): Float64Array` (bootstrap-count weighted leaf co-membership; Σ w y is the
      forest prediction) and `forestProximity(fitted, x, { oobOnly = false }): Float64Array /* [n, n] */`. The fitted
      forest does not keep the bootstrap counts, so the figure runs a session to read `state.bags`. Used by
      random-forest/ForestSurface.tsx through `_shared/forest.stage.ts`. Stand-in: `forestWeights` in
      `_shared/forest.ts`.
- [ ] **Out-of-bag curve.** `oobScore` is the final forest's only; the out-of-bag error after each of the first B
      trees is not available. Sketch: `oobCurve(session or fitted with bags, data, { scoring }): number[]`. Used by
      random-forest-importance-and-out-of-bag-estimates/OutOfBagImportance.tsx. Stand-in: the accumulation in
      `importanceStudy` (`_shared/importance.ts`).

### clustering-5 (2026-12-11)

- [ ] **Hopkins statistic.** No clustering-tendency test in `omai-engine/cluster`. Sketch:

  ```ts
  hopkinsStatistic(x, { m?: number /* default max(5, n / 10) */, reps?: number, key, reference?: 'box' | 'pca-box' }):
    { statistic: number, replicates: number[] }   // ~0.5 for uniform data, near 1 for clustered data
  ```

  Used by clustering-tendency-and-cluster-stability/TendencyStability.tsx (through `tendency.stage.ts`) and
  StructureOrNoise.tsx. Stand-in: `hopkins`, `uniformInBox` and `boundingBox` in `clustering/_shared/tendency.ts`
  (distances from `kNearest`).

- [ ] **Gap statistic and stability index for any clusterer.** `gapStatistic` and `stabilityIndex` run k-means only.
      Sketch: an optional `cluster: (x: number[][], k: number, key: Key) => number[]` on both (default k-means), so
      hierarchical, spectral or mixture clusterings can be scored. Used by
      clustering-tendency-and-cluster-stability/StructureOrNoise.tsx. Stand-in: `gap`, `referenceTrees`,
      `subsampleTrees` and `stability` in `clustering-tendency-and-cluster-stability/validity.ts` (agglomerative
      trees from `clustering/_shared/agglomerate.ts`).
- [ ] **Cluster-wise stability (Hennig).** Sketch, in `omai-engine/cluster`:
      `clusterwiseStability(x, cluster: (x, key) => number[], { reps, scheme: 'bootstrap' | 'subsample', fraction?, key }):
{ jaccard: number[] /* mean per original cluster */, dissolved: number[] }`. Used by StructureOrNoise.tsx. Stand-in:
      `stability` in `clustering-tendency-and-cluster-stability/validity.ts`.
- [ ] **Isotropic kernel density on a grid.** `gaussianKde` scales its kernel by the data covariance (Scott/Silverman
      factor) and has no flat-kernel shadow (Epanechnikov), so the density mean shift climbs at bandwidth h cannot be drawn.
      Sketch, in `omai-engine/stats`: `kde(x, { bandwidth: number | number[][], kernel: 'gaussian' | 'epanechnikov' |
'tophat' }).evaluate(points): Float64Array`. Used by mean-shift/MeanShiftClimb.tsx. Stand-in: `kdeGrid` in
      `clustering/_shared/modes.ts` (distances from `squaredDistancesToCentres`).

### survival-and-time-to-event-learning-1 (2026-12-11)

- [ ] **Cox partial-likelihood loss.** `coxPh` fits the linear model and `coxProblem` evaluates its log-likelihood for
      a coefficient vector, but no traceable loss takes arbitrary scores. Sketch, in `omai-engine/survival`:
      `coxLoss(eta: Value, plan: { order, events, riskSetEnds }, { ties: 'breslow' | 'efron' }): Value` (negative partial
      log-likelihood per event, differentiable in `eta`) with `coxLossPlan(time, event)`, plus an objective form for
      `nn.fit` and a `breslowBaseline(eta, time, event)` that `coxPredictSurvival` could share. Used by
      gradient-boosted-survival-models/BoostedRisk.tsx and neural-survival-models/DeepSurvCurves.tsx. Stand-in:
      `coxLoss`, `coxLossAndGradient` and `breslowBaseline` in `_shared/cox-loss.ts` (matches `coxPh` to 1e-13).
- [ ] **Random survival forest.** Sketch, in `omai-engine/survival` (or `ensembles`):
      `randomSurvivalForest({ trees, mtry, minLeaf, nsplit, splitRule: 'logrank' | 'logrank-score', seed })` with
      `.fit({ x, time, event })` → fitted with `cumulativeHazard(x, times)`, `survival(x, times)`, `oobMortality()` and
      permutation importance. Used by random-survival-forests/ForestCurves.tsx through `forest.stage.ts`. Stand-in:
      `growSurvivalTree`, `randomSurvivalForest`, `forestHazard` and `outOfBagConcordance` in `_shared/forest.ts`.
- [ ] **Uno's concordance.** `concordanceIndex` is Harrell's. Sketch: `unoConcordance(time, event, risk, { tau,
trainTime?, trainEvent? }): { concordance, comparable }` with the censoring weights from `censoringSurvival`. Used by
      survival-model-evaluation/CensoringMetrics.tsx and ComparablePairs.tsx. Stand-in: `unoConcordance` in
      `_shared/metrics.ts`.
- [ ] **Person-period expansion.** Sketch, in `omai-engine/survival`: `personPeriod(time, event, x, breaks, {
censoredRow: 'keep' | 'drop' | 'half' }): { subject, interval, x, y }[]` and `discreteHazard({ link: 'logit' |
'cloglog', ridge })` fitting interval effects plus coefficients. Used by discrete-time-hazard-models/PersonPeriod.tsx.
      Stand-in: `personPeriod`, `fitDiscreteHazard` and `hazardAndSurvival` in `_shared/person-period.ts` (on
      `linearModel` binomial).
- [ ] **Penalised Cox path.** `coxPh` has no penalty. Sketch: `coxPath(data, { alpha, lambdas?, nLambda, ratio,
standardise, penaltyFactor })` → `{ lambdas, coefs }` and `cvCoxPath(data, { folds, criterion: 'verweij' |
'concordance', key })` → `{ mean, se, best, oneSe }`. Used by penalised-cox-regression/CoxLassoPath.tsx through
      `path.stage.ts`. Stand-in: `fitPenalisedCox`, `coxPath` and `coxLassoStudy` in `_shared/cox-path.ts` (Newton
      rounds on the diagonal working weights with the gaussian `linearModel` elastic net inside).
- [ ] **Cox and AFT losses for boosting.** `gradientBoostingRegressor` takes regression losses only. Sketch: `loss:
'cox' | { aft: 'normal' | 'logistic' | 'extreme', sigma }` with targets `{ time, event }`, the Breslow baseline
      on the fitted model. Used by gradient-boosted-survival-models/BoostedRisk.tsx through `boost.stage.ts`. Stand-in:
      `boostCox` in `_shared/boosted-cox.ts` (one `decisionTreeRegressor` per round on the martingale residuals).
- [ ] **Cumulative incidence.** Sketch: `cumulativeIncidence(time, cause, { causes }): { time, incidence: number[][],
survival }` (Aalen–Johansen) and later `fineGray(time, cause, x, { cause })`. Used by
      competing-risks/CumulativeIncidence.tsx. Stand-in: `cumulativeIncidence` in `_shared/competing.ts` (on
      `kaplanMeier`).

### trees-and-ensembles-2

- [ ] **Natural gradient boosting (NGBoost).** No distributional boosting in `omai-engine/ensembles`. Sketch:
      `ngboost({ dist: 'normal' | 'laplace' | 'lognormal' | 'poisson' | Distribution family, score: 'logScore' | 'crps',
natural: true, nEstimators, learningRate, base: { maxDepth, minSamplesLeaf }, minibatchFrac })` with
      `.fit({ x, y }, { key })` → fitted with `predictDist(x)` (a dists object per row), `staged(x)` (parameters per
      round) and `scalings` (the line-search ρ per round). Fisher information per family (normal in (μ, log σ):
      diag(1/σ², 2)). Used by probabilistic-boosting/NaturalGradientBoosting.tsx through `ngboost.stage.ts`. Stand-in:
      `ngboostNormal` in `_shared/ngboost.ts` (one `decisionTreeRegressor` per parameter per round on `grad` through
      `gaussianNll`, halving line search).
- [ ] **Ordered target statistics.** `targetEncoder` gives in-sample (`transform`) and out-of-fold
      (`params.crossFitted`) encodings only. Sketch, in `omai-engine/learn/preprocessing`: `targetEncoder({ smooth,
targetType, scheme: 'greedy' | 'out-of-fold' | 'ordered', permutations })` or a standalone
      `orderedTargetStatistics(codes, y, { prior, weight, key }): number[]`; later an ordered-boosting option on
      `gradientBoostingClassifier`/`Regressor` (`boosting: 'plain' | 'ordered'`, supporting models on prefixes of
      length 2^j). Used by ordered-boosting-and-categorical-features/TargetStatistics.tsx through `ordered.stage.ts`.
      Stand-in: `orderedTargetStatistics` in `_shared/ordered.ts`.

### density-estimation-1 (2026-12-11)

- [ ] **k-nearest-neighbour density estimate.** `neighbourIndex` finds the neighbours; nothing turns them into a
      density. Sketch, in `omai-engine/stats`: `knnDensity(data: TensorLike, queries: TensorLike, { k, metric?, unbiased?:
boolean }): { density: Tensor; radius: Tensor; neighbours: number[][] }` with `density = k / (n c_d r_k^d)` (or
      `(k − 1)` with `unbiased`), `c_d = π^(d/2)/Γ(d/2 + 1)`; and a sample-point (Abramson) variant
      `variableKde(data, { k, alpha: 0.5, pilot })` whose per-point bandwidths come from the pilot density. Used by
      k-nearest-neighbour-density-estimation/KnnDensity.tsx. Stand-in: `knnDensity` and `unitBallVolume` in
      `density-estimation/_shared/knn.ts`.
- [ ] **Sheather–Jones bandwidth.** `gaussianKde` and `bandwidthCrossValidation` offer Scott, Silverman and the two
      cross-validations, but no plug-in selector. Sketch, in `omai-engine/stats`: `bandwidthSheatherJones(x, { method:
'ste' | 'dpi', binned?: number })` (R's `bw.SJ`, exact pair sums or linear binning onto `binned` nodes), the
      functional estimates `densityFunctional(x, order: 4 | 6, pilot)`, and `gaussianKde({ bandwidth: 'sheather-jones' |
'isj' })` (Botev's improved Sheather–Jones as a second option). Used by bandwidth-selection/BandwidthSelectors.tsx
      through `selectors.stage.ts`. Stand-in: `bandwidthSheatherJones`, `psi4`, `psi6` in
      `density-estimation/_shared/bandwidth.ts` (with `brentq`).
- [ ] **Bandwidth matrices in `gaussianKde`.** `gaussianKde` takes only a scalar factor times the data covariance.
      Sketch: `gaussianKde(data, { bandwidthMatrix: TensorLike })` and `bandwidthMatrix(data, { class: 'scalar' |
'diagonal' | 'full', rule: 'scott' | 'silverman' | 'plug-in' | 'scv' })` (the plug-in and smoothed cross-validation
      selectors of Chacón and Duong for full matrices). Overlaps the clustering-5 `kde` sketch with `bandwidth:
number[][]`; one export could serve both. Used by multivariate-kernel-density-estimation/BandwidthMatrices.tsx.
      Stand-in: `kdeWithMatrix` (a `mixtureSameFamily` of one batched `multivariateNormal`) and `referenceBandwidth` in
      `density-estimation/_shared/bandwidth-matrix.ts`.
- [ ] **Kernels other than Gaussian.** The clustering-5 `kde` sketch (Epanechnikov and box kernels) is needed here too:
      kernel-density-estimation/BandwidthExplorer.tsx still sums the Epanechnikov and box kernels in its `kde.ts`.
- [ ] **Noise-contrastive estimation.** Sketch, in `omai-engine/learn` or `stats`: `noiseContrastiveEstimation({
logModel: (theta: Value, x: TensorLike) => Value, theta0, noise: Distribution, nu, key, solver? }): { theta, c,
logLikelihood, converged }`, the binary classification log-likelihood with the offset `−log(ν q(x))` and a free `c`,
      maximised by `newtonMle` or any `smoothSolvers` mode; a ranking variant `rankingNce` for conditional models. Used by
      noise-contrastive-estimation/NceFit.tsx through `nce.stage.ts`. Stand-in: `fitNce` and `fitMle` (maximum likelihood
      with the normaliser by quadrature) in `density-estimation/_shared/nce.ts`.
- [ ] **Histogram cross-validation and equal-count bins.** `histogramBinEdges` has the rules but no data-driven
      width. Sketch: `histogramBinEdges(x, { bins: 'cv' })` minimising `2/((n − 1)h) − (n + 1)/((n − 1)h) Σ p̂²`, and
      `bins: { quantiles: m }` for equal-count edges. Used by histogram-density-estimation/HistogramExplorer.tsx.
      Stand-in: `histogramCv` and `equalCountHistogram` in `density-estimation/_shared/histograms.ts`.

### covariance-estimation-1 (2026-12-11)

- [ ] **Covariance thresholding, banding and tapering.** Sketch, in `omai-engine/covariance`:
      `regulariseCovariance(s: TensorLike, { rule: 'hard' | 'soft' | 'adaptive' | 'scad' | 'band' | 'taper', level:
number, scale?: 'covariance' | 'correlation' }): number[][]` (diagonal kept; taper weights 1 up to lag k/2, linear to
      0 at lag k), plus `selectThreshold(x, { rule, levels, splits, key })` choosing the level by Bickel–Levina random
      splitting. Used by covariance-thresholding-and-banding/ThresholdBand.tsx. Stand-in: `thresholdCovariance` in
      `covariance-estimation/_shared/covariance.ts`.
- [ ] **POET (principal orthogonal complement thresholding).** Sketch: `poetCovariance(x | s, { factors: number |
'eigenvalue-ratio' | 'ic', threshold: number, rule?: 'soft' | 'hard' | 'adaptive' }): { covariance, loadings,
residual, factors }`, reusing `eigenSpectrum` and the thresholding above; a `poetEstimator` for the estimator
      registry. Used by factor-model-covariance-estimation/FactorRisk.tsx. Stand-in: `poetCovariance` in
      `covariance-estimation/_shared/covariance.ts` (top-k eigencomponents plus a residual soft-thresholded on the
      correlation scale).
- [ ] **Tyler's M-estimator of scatter.** Sketch: `tylerScatter(x, { location?: number[] | 'spatial-median', tol,
maxIter, normalise?: 'trace' | 'determinant' | 'chi2-median' }): { scatter, location, iterations, converged }`, and a
      general `mEstimatorScatter(x, { weight: (d2: number) => number })` for Maronna's family. Used by
      robust-covariance-estimation/ContaminatedCloud.tsx. Stand-in: `tylerScatter` (fixed point about the coordinate
      median) and `coordinateMedian` in `covariance-estimation/_shared/covariance.ts`.
- [ ] **Global minimum-variance weights.** Sketch: `minimumVarianceWeights(covariance): number[] | null` and
      `portfolioRisk(w, covariance)` in `stats` or a finance module, the standard downstream test of a covariance
      estimate. Used by factor-model-covariance-estimation/FactorRisk.tsx. Stand-in: same names in
      `covariance-estimation/_shared/covariance.ts`.
- [ ] **Speed of `covarianceEstimator({ method: 'empirical' })`.** About 300 ms for a 400 × 200 sample, against about
      8 ms for `matmul(transpose(x), x)`. The figures form the sample covariance with `matmul` (`sampleCovariance` in
      `covariance-estimation/_shared/covariance.ts`) for drags.

### online-convex-optimisation-1

- [ ] **Coin betting (parameter-free online learning).** `omai-engine/optim` has OGD, FTRL, Hedge, exponentiated
      gradient, ONS, AdaGrad and p-norm mirror descent, but no parameter-free learner. Sketch: `coinBetting({
initialWealth = 1, bettor: 'kt' | 'shiftedKt' })` → `OnlineLearner<{ wealth, coins, x }>` for unconstrained OCO in
      a Hilbert space (Orabona and Pál 2016, Algorithm 1: x_t = (Σ_{s<t} −g_s / t) · Wealth_{t−1}, gradients of norm ≤ 1),
      plus `coinBettingRegretBound(T, normU, initialWealth)` = |u| √(T ln(1 + 24T²|u|²/ε²)) + ε(1 − 1/(e√(πT))); later
      the constrained reduction of Cutkosky and Orabona (2018). Used by parameter-free-online-learning/CoinBetting.tsx
      through `coin.stage.ts`. Stand-in: `coinBetting`, `coinBettingBound` in
      `online-convex-optimisation/_shared/coin-betting.ts` (implements the engine's `OnlineLearner`, driven by `runOnline`).
- [ ] **Bandit (zeroth-order) online gradient descent.** No bandit-feedback OCO learner. Sketch: `banditGradientDescent({
delta, learningRate, radius, points: 1 | 2 })` as an algorithm whose round sees only loss values: plays
      y_t = x_t + δu_t (u_t uniform on the sphere, keyed), forms the one-point estimate (d/δ) f_t(y_t) u_t (or the two-point
      (d/2δ)(f_t(x+δu) − f_t(x−δu))u), and steps x_{t+1} = Π_{(1−δ/r)K}(x_t − ηĝ_t) (Flaxman, Kalai and McMahan 2005;
      Shamir 2017). A `runBandit`-style runner returning `{ centres, plays, estimates, paid, regret }` against a
      comparator. Used by bandit-convex-optimisation/OnePointBandit.tsx through `bandit.stage.ts`. Stand-in:
      `banditGradientDescent` in `online-convex-optimisation/_shared/bandit.ts` (on the engine's `onlineGradientDescent`
      and `Generator`).
- [ ] **Small conveniences seen while composing the OCO figures.** `onlineGradientDescent` starts at 0 even when
      `project` maps 0 elsewhere (the simplex): an `init` option (`start` point, or "project the start") would avoid the
      play-wrapping in `online-mirror-descent/omd.stage.ts`. `runOnline` with `experts: true` evaluates every expert's
      loss through the traced loss once per round (N calls); reading `linearLosses` rows directly would make N = 256 cheap.
      `hindsightComparator` takes a box only; a `ball` option would match `onlineGradientDescent`'s and
      `onlineNewtonStep`'s `radius`.

### multi-task-and-meta-learning-1 (2026-12-11)

- [ ] **Meta-learning runs (MAML, first-order MAML, Reptile).** omai-engine has `grad` that nests (second-order
      MAML works through it) but no meta-learning loop. Sketch: `metaLearn({ model, sampleTask: (key) => { support,
query }, method: 'maml' | 'fomaml' | 'reptile' | 'anil', innerSteps, innerRate, outerOptimiser, metaBatch,
iterations, key, firstOrder? })` → `{ params, history }`, plus `adapt(model, params, support, { steps, rate })` →
      adapted params, differentiable when called inside `grad`. Reptile's outer step is ε(θ − mean φ) with an ε schedule.
      Used by meta-learning/MetaSine.tsx, reptile/MetaTrainingCurves.tsx and
      comparing-few-shot-learning-methods/FewShotComparison.tsx through `sine-meta.stage.ts`. Stand-in: `metaTrain`,
      `adaptParams`, `adaptationPath` in `multi-task-and-meta-learning/_shared/sine-meta.ts` (engine `mlp`, `grad`,
      `sgd`, `adam`, `applyUpdates`), and the closed-form quadratic meta-gradients in `_shared/quadratic-tasks.ts`.
- [ ] **Sine-wave task distribution.** Sketch: `sineTasks({ amplitude: [0.1, 5], phase: [0, π], x: [−5, 5] })` in
      `omai-engine/datasets` → `{ sample(key) → { amplitude, phase }, points(task, key, n) → { x, y } }`, the standard
      few-shot regression benchmark of Finn et al. (2017). Stand-in: `sampleTask`, `taskPoints` in `_shared/sine-meta.ts`
      (on the engine's `curve`).
- [ ] **Multi-task gradient combination.** Sketch in `omai-engine/optim`: `pcGrad(grads, { key? })` (projection of
      conflicting gradients, Yu et al. 2020, random task order when keyed), `mgdaDirection(grads)` →
      `{ weights, direction }` (min-norm point of the convex hull, Sener and Koltun 2018), `cagrad(grads, { c })`, and
      `gradNormWeights` / `uncertaintyWeights` as loss-weighting transforms; ideally as `GradientTransformation`s over a
      list of task gradients. Used by gradient-conflict-in-multi-task-learning/GradientSurgery.tsx. Stand-in: `pcGrad`,
      `mgdaDirection` (on the engine's `quadprog`), `combine`, `descend` in `_shared/gradient-surgery.ts`.
- [ ] **Linear self-attention and in-context regression prompts.** `omai-engine/nn` has no linear (softmax-free)
      self-attention layer. Sketch: `LinearSelfAttention(dim, { heads?, key })` with `apply(params, tokens [b, n, d])`
      (z ← z + (1/n) P Zᵀ-masked (Z Q zᵀ)), and a `linearRegressionPrompts({ d, sigma, n, key })` dataset returning
      tokens and targets (Garg et al. 2022; von Oswald et al. 2023). Used by
      black-box-meta-learning/InContextRegression.tsx through `in-context-regression.stage.ts`. Stand-in: `initLsa`,
      `lsaPredict`, `trainLsa`, `samplePrompts` in `_shared/in-context-regression.ts` (engine `matmul`, `swapaxes`,
      `sliceAxis`, `adam`, `clipByGlobalNorm`, `solve` for the ridge baseline). Multi-layer stacks are unstable
      for context lengths below the training range; an engine version could offer the von Oswald initialisation.
- [ ] **Attribute-based zero-shot classification.** Sketch: `attributeClassifier({ estimator, attributes: number[][]
(classes × attributes) })` → `fit({ x, y })` on seen classes and `scores(x, classes)` (direct attribute
      prediction, Lampert et al. 2014), with `calibratedStacking(scores, seen, gamma)` and a `generalisedZeroShot`
      metric (seen, unseen and harmonic-mean per-class accuracy). Used by zero-shot-learning/AttributeTransfer.tsx.
      Stand-in: `attributeScores`, `generalisedAccuracy` in `_shared/attributes.ts` (per-attribute engine
      `linearModel({ family: 'binomial' })`).
- [ ] **Episodic few-shot classification.** Sketch: `fewShotEpisodes({ classes, ways, shots, queries, key })` sampler
      over a labelled dataset, `prototypicalLoss(embeddedSupport, ways, shots, embeddedQueries)` in `omai-engine/losses`,
      and `nearestCentroid` scoring of an episode. Used by comparing-few-shot-learning-methods/FewShotComparison.tsx
      through `few-shot-classes.stage.ts`. Stand-in: `prototypeLogits`, `trainEmbedding`, `episodeAccuracies` in
      `_shared/few-shot-classes.ts` (engine `mlp`, `Linear`, `crossEntropy`, `adam`, `permutation`).

### domain-adaptation-1 (2026-12-11)

- [ ] **Gradient reversal.** `omai-engine/autodiff` has `stopGradient` and `customVjp` but no gradient reversal
      layer. Sketch: `gradientReversal(x, lambda)` → identity forward, −λ times the cotangent backward (Ganin and
      Lempitsky 2015). Stand-in: `reverseGradient` in `domain-adaptation/_shared/adaptation.ts` (2·stopGradient(z) − z).
- [ ] **Unsupervised domain adaptation run.** Sketch: `adaptDomains({ extractor, head, source: { x, y }, target: { x },
method: 'source-only' | 'importance' | 'coral' | 'mmd' | 'dann', weight, schedule?, classWeighting?, steps,
optimiser, key })` → `{ params, history }`, with DANN's λ_p = λ(2/(1+e^{−10p})−1) schedule, minibatched alignment
      terms and PADA class weights γ_k = mean target softmax / max (Cao et al. 2018) as an option. Used by
      comparing-domain-adaptation-methods/MethodComparison.tsx, feature-alignment-methods/AlignmentFeatures.tsx and
      open-set-and-partial-domain-adaptation/LabelSpaceShift.tsx through `_shared/adapt-runs.stage.ts`. Stand-in:
      `adapt`, `domainClassifierWeights` in `_shared/adaptation.ts` (engine `mlp`, `Linear`, `crossEntropy`,
      `binaryCrossEntropyWithLogits`, `coral`, `mmd`, `linearModel`, `adam`, `pca`).
- [ ] **TrAdaBoost.** `omai-engine/ensembles` has `adaBoostClassifier` but no transfer boosting. Sketch:
      `trAdaBoostClassifier({ estimator, rounds, targetShare?, dynamic? })` → `fit({ x, y, domain })` where `domain` marks
      source and target rows; target error only, AdaBoost update on target rows, fixed Hedge factor
      1/(1+√(2 ln n / N)) on source rows, vote of the second half of the rounds; `dynamic` adds Al-Stouhi and Reddy's
      C_t = 2(1 − ε_t) correction; per-round weights exposed for figures. Used by
      instance-transfer-and-tradaboost/TrAdaBoostRounds.tsx. Stand-in: `trAdaBoost`, `trAdaVote` in
      `_shared/tradaboost.ts` (engine `decisionTreeClassifier` with weights).
- [ ] **Group DRO objective.** `omai-engine/losses` has `irmObjective` and `vrexObjective` but no group DRO. Sketch:
      `groupDro({ stepSize })` → a stateful objective `(environments, state) → { total, q, state }` that updates
      q_e ← q_e exp(η R_e) / Z and returns Σ q_e R_e (Sagawa et al. 2020), matching the `EnvironmentBatch` interface.
      Used by domain-generalisation/InvariantFits.tsx through `_shared/invariance-runs.stage.ts`. Stand-in: the
      `group-dro` branch of `fitInvariant` in `_shared/invariance.ts`.
- [ ] **Closed-form CORAL transform (optional).** Sketch: `coralTransform(source, target, { eps })` →
      X_S C_S^{−1/2} C_T^{1/2} (Sun et al. 2016), for whitening–recolouring figures. Not yet used by a figure; the
      feature-alignment worked example computes it by hand.

### generalised-linear-models-2

The engine had every general method this batch needed (`multinomial`, `zeroInflated`, `hurdle`, `zeroInflatedCounts`,
`makeBlobs`, `truncated`, `zeroInflatedPoisson`, binomial probit and cloglog links, `alphaMax`, `logGrid`). Three
small items:

- [ ] **`predictDistribution` on the count models.** `zeroInflated` and `hurdle` expose `predict`, `predictZero`,
      `predictInflation` and `predictCount` but not the per-row law, as `multinomial` does. Sketch:
      `predictDistribution(x) => Distribution` (batched): `zeroInflated(base(mu), { probs: pi })` for the zero-inflated
      model, and a hurdle law with `P(0) = pi` and `(1 - pi) truncated(base(mu), { low: 1 })` above zero. Used by
      zero-inflated-and-hurdle-models/ExcessZeros.tsx (fitted count frequencies, a rootogram); composed today in
      `generalised-linear-models/_shared/zero-inflated.ts` from `zeroInflatedPoisson`, `poisson` and `truncated`.
- [ ] **`truncated` on a discrete base with a non-integer bound.** `truncated(poisson(2), { low: 0.5 }).prob(1)` is
      0.2707 (the untruncated pmf) while `{ low: 1 }` gives the correct 0.3130: the normaliser seems to use
      `1 - F(low - 1)` rather than `1 - F(ceil(low) - 1)`. The site passes `low: 1`.
- [ ] **An EM solver for the count models (optional, for teaching).** `countModelAlgorithm` runs Newton steps. A
      `solver: 'em'` value (E-step: the posterior probability that each zero is structural; M-step: a fractional logistic
      regression and a weighted Poisson or NB regression by `fitLinear`) logging `structuralProbability` per step would let
      a figure scrub Lambert's EM iterates. The note's worked example quotes EM numbers computed by hand.

### robust-and-quantile-regression-2 (2026-12-11)

RANSAC and Theil–Sen figures (`random-sample-consensus-and-theil-sen-regression/`). The engine's `linearOutliers`,
`ransacAlgorithm`, `runAlgorithm`, `theilSen` and `median` are used as they are; one method is composed in
`_shared/consensus.ts` and one engine state is wrapped.

- [ ] **Classical Theil–Sen and repeated median for one feature** (scipy's `theilslopes` and `siegelslopes`).
      `linear.theilSen` is the multivariate spatial-median form, which for one feature differs from the median of the
      pairwise slopes (1.13 against 1.16 on the figure's default data). Sketch, in `omai-engine/stats`:

  ```ts
  theilslopes(x: TensorLike, y: TensorLike, { alpha = 0.95, method: 'separate' | 'joint' = 'separate' }):
    { slope, intercept, lowSlope, highSlope, slopes: Float64Array /* sorted pairwise slopes */ }
  siegelslopes(x: TensorLike, y: TensorLike): { slope, intercept }   // median over i of median over j of s_ij
  ```

  `lowSlope`/`highSlope` from the null distribution of Kendall's tau (Sen 1968). Used by TheilSenSlopes.tsx. Stand-in:
  `pairwiseSlopes` and `sensSlopeLine` in `_shared/consensus.ts`.

- [ ] **Per-trial RANSAC state.** `RansacState` keeps only the best model; a Player that draws each trial needs the
      trial's own sample, model and inliers. Sketch: add `lastSample: number[]`, `lastModel: M | undefined` and
      `lastInliers: number[]` to `RansacState` (and log them). Used by RansacTrials.tsx. Workaround: `ransacTrace` in
      `_shared/consensus.ts` wraps the model's `fit` and the algorithm's `step` to record them.
- [ ] **RANSAC regressor estimator** (scikit-learn's `RANSACRegressor`): the generic `ransac` needs a hand-written
      fit and residual for a linear model. Sketch, in `omai-engine/linear`:
      `ransacRegressor({ base?: Estimator /* default least squares */, minSamples?, residualThreshold?: number | 'mad',
maxTrials = 100, stopProbability = 0.99 }).fit(data, { key }) => { coef, intercept, inliers: boolean[], trials }`.
      Would replace `ransacTrace`'s model plumbing in `_shared/consensus.ts`.

### density-estimation-2 (2026-12-11)

- [ ] **Multivariate likelihood cross-validation in `gaussianKde`.** `bandwidth: 'cv-likelihood'` is univariate only.
      Sketch, in `omai-engine/stats`: `gaussianKde(data, { bandwidth: 'cv-likelihood' | 'cv-least-squares' })` for `[N, D]`
      data, choosing the factor c of the kernel covariance c² Σ̂ by the leave-one-out log-likelihood Σᵢ log f̂₋ᵢ(xᵢ), with
      f̂₋ᵢ(xᵢ) = (n f̂(xᵢ) − K(0)) / (n − 1); plus `bandwidthCriterion(x, factor, { method })` for `[N, D]`. Used by
      comparing-density-estimators/EstimatorComparison.tsx through `comparison.stage.ts`. Stand-in: `kdeLikelihoodFactor`
      (a 20-point log grid of factors over `gaussianKde`) in `density-estimation/_shared/comparison.ts`.
- [ ] **A histogram as a distribution** (scipy.stats `rv_histogram`). `histogram` and `histogram2d` give counts, not a
      density to evaluate or score. Sketch, in `omai-engine/dists` or `stats`: `histogramDistribution(x: TensorLike, { bins:
Bins | [Bins, Bins], range?, pseudocount?: number }): Distribution` with `prob`, `logProb`, `cdf` (1-D) and `sample`,
      for `[N]` or `[N, 2]` data, where a pseudocount spreads mass uniformly over the range so that empty bins score a
      finite log density. Used by comparing-density-estimators (held-out log-likelihood of a histogram). Stand-in:
      `fitHistogram` in `density-estimation/_shared/comparison.ts` (engine `iqr`, `histogram`, `histogram2d`).

### evaluation-1 (2026-12-11)

Detector comparison (`anomaly-detection/evaluation/comparing-anomaly-detectors/`). Every detector is the engine's
(`isolationForest`, `localOutlierFactor`, `knnDetector`, `oneClassSvm`, `svdd`, `ellipticEnvelope` with
`'empirical'` and `'mcd'`, `pca`), scored by `rocAucScore`, `averagePrecisionScore` and `rocCurve`. Two gaps:

- [ ] **ADBench synthetic anomaly types** (Han et al. 2022, section 3.3.2). Sketch, in `omai-engine/data` beside
      `withOutliers`:

  ```ts
  anomalyTypes(normal: Distribution | Generated<TabularData>, {
    type: 'local' | 'global' | 'dependency' | 'clustered', n: number, contamination: number, key: Key,
    alpha?: number,   // defaults 5 (local: covariance scale), 1.1 (global: feature-range scale), 5 (clustered: mean scale)
  }): Generated<TabularData>   // truth.latents.anomaly (bool [n]); truth.logRatio = log p1(x) - log p0(x) when known
  ```

  With a fitted or given Gaussian mixture as `normal`: local scales every covariance by alpha, clustered scales every
  mean by alpha, global draws uniformly on [alpha min, alpha max] of each feature, dependency draws each feature
  independently from its marginal (ADBench uses a vine copula and KDE marginals; the product of the mixture's marginals
  is exact for a mixture). The oracle log ratio is the Neyman-Pearson score, the ceiling for every detector. Stand-in:
  `anomalySet` in `evaluation/_shared/anomaly-types.ts`.

- [ ] **A PCA reconstruction-error detector** with the outlier verbs. The anomaly index lists "PCA reconstruction error"
      among its statistical detectors but no export provides it; the site composes
      `||x - inverseTransform(transform(x))||^2` from `pca`. Sketch, in `omai-engine/anomaly`:
      `pcaDetector({ nComponents, statistic: 'q' | 't2' | 'both', contamination })` returning `OutlierVerbs`
      (`scoreSamples` = the Q statistic, or Hotelling's T^2), with the Jackson-Mudholkar control limit as the threshold.
      Used by `compare-detectors.stage.ts` and the note `principal-component-reconstruction-error`.

### foundations-1 (2026-12-11)

Feedforward foundations (`feedforward-networks/foundations/`). The figures use the engine's `mlp`, `fit`, `KAN`,
`kanCurves`, `suggestSymbolic`, `neuralField` (fourier and siren), `conv2d`, `Linear`, `layerNorm`, `mish` and
the datasets. Three gaps:

- [ ] **A hypernetwork module.** Sketch, in `omai-engine/nn`:

  ```ts
  class HyperNetwork extends Module {
    constructor(
      target: Module | ParamLayout,
      conditioning: number,
      options: {
        hidden?: number[]
        activation?: () => Module
        chunks?: number
        outputScale?: 'target-init' | number
        key: Key
      },
    )
    weights(params, z: TensorLike): Value // [n, P] generated target parameters
    applyTarget(params, z: TensorLike, x: TensorLike): Value // target forward with per-row generated weights
  }
  ```

  `applyTarget` runs the target batched over rows that each carry their own weights (a batched matmul per layer),
  differentiable in `params`; `outputScale: 'target-init'` scales the last layer so generated weights start with the
  target's default initialisation variance; `chunks` generates the weights in chunks from a learned chunk embedding.
  Used by hypernetwork/HyperSine.tsx through `hyper.stage.ts`. Stand-in: `targetLayout`, `applyGenerated` (tanh
  perceptron targets only), `hyperNetwork`, `generated`, `flatParams`/`paramsFrom` (on `ravel`) in
  `foundations/_shared/hypernetwork.ts`.

- [ ] **MLP-Mixer and gMLP blocks.** Sketch, in `omai-engine/nn` beside the transformer blocks:
      `new MixerBlock({ patches: S, channels: C, tokenHidden: DS, channelHidden: DC, key })` (forward on `[B, S, C]`:
      token MLP over S per channel and channel MLP over C per patch, each after LayerNorm with a residual) and
      `new SpatialGatingUnit({ patches: S, channels: 2e, causal?: boolean, key })` (Z₁ ⊙ (W LN(Z₂) + b) with W ≈ 0 and
      b = 1 at init). Used by mlp-mixer/MixingMatrices.tsx and the note's worked example. Stand-in: `mixerBlockParts`,
      `mixerBlock` (unbatched `[S, C]`), `spatialGatingUnit` in `foundations/_shared/mlp-mixer.ts`.
- [ ] **Activation patterns and linear regions of a ReLU network.** Sketch, in `omai-engine/nn` (or `inspect`):
      `activationPatterns(net: Module, x: TensorLike): { codes: Uint8Array[]; ids: Int32Array; count: number }` for any
      sequential network with piecewise-linear activations (ReLU, leaky ReLU, hard tanh), and
      `linearRegions(net, { box: [lo, hi][], resolution } | { line: [a, b], exact: true })` counting regions on a grid, or
      exactly along a segment by walking breakpoints. Used by depth-versus-width/LinearRegions.tsx. Stand-in:
      `activationPatterns`, `planeRegions`, `deepPlaneRegionsLowerBound` in `foundations/_shared/linear-regions.ts`.

### training-2

- [ ] **Random pruning masks.** Sketch, in `omai-engine/nn` beside `magnitudeMask`:
      `randomMask(params: Params, sparsity: number | Record<string, number>, key: Key, options?: { include?: (path) => boolean })`
      returning masks with the given fraction removed per layer (or globally), the control that lottery-ticket and
      pruning-at-initialisation studies compare against. Used by lottery-ticket-hypothesis/LotteryTickets.tsx through
      `lottery-run.ts`. Stand-in: `magnitudeMask` on uniform noise with each layer's `sparsityOf` in
      `training/_shared/lottery-run.ts`.

### nonlinear-regression-1 (2026-12-11)

Swapped to the engine in `regression/nonlinear-regression/_shared/splines.ts`: `bspline` design matrices, the exact
`derivativePenalty`, `solve` and `slogdet` (the module also serves the additive-model chapter). Four gaps remain:

- [ ] **Weights of a linear smoother.** Sketch, in `omai-engine/stats/smoothing`:
      `smootherWeights(method: 'nadarayaWatson' | 'localLinear' | 'loess' | 'smoothingSpline', x, at, options): Tensor`
      returning the `[m, n]` matrix L with estimate(at) = L y (rows are the equivalent kernels; at = x gives the smoother
      matrix, whose trace is the effective degrees of freedom), or a `weights: true` option on `nadarayaWatson`,
      `localLinear` and `makeSmoothingSpline` (for the spline, a function `influence(at)` from Reinsch's band). Used by
      kernel-regression/KernelRegressionExplorer.tsx and smoothing-splines/LambdaSweep.tsx. Stand-in: `smootherWeights`
      (the smoother applied to each unit response, n fits per row) in `_shared/linear-smoothers.ts`.
- [ ] **LOESS diagnostics.** Sketch: `loess(x, y, options, at, { diagnostics: true })` returning
      `{ fitted, enp, traceL, robustnessWeights, localFit(x0) → { coef, halfWidth } }` as R's `loess` reports (enp,
      one.delta, two.delta), and `loessSpan(x, y, { degree, spans, criterion: 'aicc' | 'gcv' })` for Hurvich, Simonoff
      and Tsai's AICc. Used by local-regression/LoessExplorer.tsx and SpanChoice.tsx. Stand-in: `localFit`,
      `robustWeights`, `loessFit`, `spanCriteria` in `_shared/loess.ts`.
- [ ] **Fourier and wavelet bases for regression.** Sketch, in `omai-engine/stats/smoothing` beside `bs` and `ps`:
      `fourierBasis(x, { period, harmonics, intercept? }): SmoothBasis` (columns 1, sin 2πkx/P, cos 2πkx/P, with an
      optional derivative penalty diag((2πk/P)^4)) and `waveletBasis(x, { wavelet: 'haar' | 'db4' | …, level, range }):
SmoothBasis` (the discrete wavelet functions at the inputs). Used by basis-expansions/BasisComparison.tsx. Stand-in:
      `design` (Fourier written out; Haar from `waverec` of unit coefficient vectors) in `_shared/bases.ts`.
- [ ] **Silverman's equivalent kernel of the smoothing spline.** Sketch: `splineEquivalentKernel(lambda, n, density?)`
      returning `{ bandwidth, kernel(u) }` with K(u) = ½ e^(−|u|/√2) sin(|u|/√2 + π/4) and h = (λ/(n p))^(1/4) for the
      unnormalised criterion of `makeSmoothingSpline`. Used by smoothing-splines/LambdaSweep.tsx. Stand-in:
      `silvermanKernel`, `splineBandwidth` in `_shared/linear-smoothers.ts`.

### gaussian-processes-1 (2026-12-11)

Swapped to the engine: `gaussian-processes/_shared/laplace.ts` (`gpClassifier`, Laplace, logit) and the prior draws of
covariance-functions/PriorSamples.tsx (engine kernels and Cholesky, via the new `_shared/kernels.ts`). Not swapped:
`_shared/gp.ts`, whose scalar-closure kernels still serve GpRegression, MarginalLikelihood, ArdSurface, SparseGp and the
hierarchical and GP-LVM figures. Gaps:

- [ ] **Iterative GP inference (CG with stochastic Lanczos quadrature).** Sketch, in `omai-engine/gp`:
      `gpRegression.with({ solver: 'cholesky' | 'cg', cg: { rtol, maxIterations, preconditioner: 'none' | 'jacobi' |
{ pivotedCholesky: rank } }, logdet: { probes, lanczosSteps, key } })`, or a standalone
      `gpConjugateGradient({ kernel, alpha }, x, y, options)` returning `{ alpha, iterations, logdet, logMarginalLikelihood,
grad }` with the BBMM batched solve (y and the probes in one block CG, Lanczos coefficients from the same iterations),
      a pivoted-Cholesky preconditioner and its log-determinant correction. `stochasticLogdet` on its own is biased on
      kernel matrices (−318.8 against −343.7 at n = 100, σ² = 0.01, 10 probes), so a preconditioned version matters. Used by
      scalable-and-deep-gaussian-processes/ScalingStudy.tsx. Stand-in: `cg` + `stochasticLogdet` composed in
      `scaling.stage.ts`.
- [ ] **Structured kernel interpolation.** Sketch, in `omai-engine/kernels`: `skiKernel(base, { grid: number | number[][],
interpolation: 'cubic' })` whose `k` returns a lazy operator W K_UU Wᵀ with a Toeplitz/Kronecker `matvec`, usable by
      the CG solver above. Not used by a figure yet (scalable note text only).
- [ ] **State-space form of Matérn kernels.** Sketch: `maternStateSpace({ nu, lengthScale, variance })` returning
      `{ F, L, Qc, H, Pinf }` and `discretise(model, dt)`, so the Kalman filter and smoother in `omai-engine/dynamics/filtering`
      run GP regression in O(N). Not used by a figure yet.
- [ ] **Coregionalisation (ICM/LMC) kernel.** Sketch, in `omai-engine/kernels`: `coregionalisationKernel(base,
{ outputs, rank, b?: number[][] })` on rows (x, output index) with B = W Wᵀ + diag(κ) as learnable hyperparameters,
      and `lmcKernel([{ base, rank }, …], outputs)`. Used by multi-output-gaussian-processes/Coregionalisation.tsx.
      Stand-in: `outputCovarianceKernel`, `coregionalisationKernel` (defineKernel with one-hot rows, B fixed) in
      `_shared/multi-output.ts`.
- [ ] **Deep GP prior and doubly stochastic variational inference.** Sketch, in `omai-engine/gp`:
      `deepGpPrior({ layers: [{ kernel, outputs }], inputSkip?: boolean }).sample(x, key)` returning every layer's values,
      and a `deepGp` estimator (`.with({ layers, inducing, likelihood, samples })`, Salimbeni and Deisenroth's DSVI with a
      linear mean on inner layers). Used by deep-gaussian-processes/DeepPriorDraws.tsx. Stand-in: `deepGpDraw`,
      `twoLayerCovariance` in `_shared/deep.ts`.
- [ ] **Kernel spectral densities.** Sketch: a `spectralDensity(s)` method on stationary kernels (squared exponential,
      Matérn ν, rational quadratic, spectral mixture, sums and scalings), returning S(s) with k(τ) = ∫ S(s) e^{2πisτ} ds.
      Also needed by random features and Hilbert-space approximations. Used by covariance-functions/MaternSmoothness.tsx
      and SpectralMixture.tsx. Stand-in: `maternSpectralDensity`, `spectralMixtureDensity` in `_shared/kernels.ts`.
- [ ] **Heteroscedastic GP regression.** Sketch: `svgp` likelihood `{ kind: 'heteroscedasticGaussian' }` with a second
      latent GP for the log noise variance (Lázaro-Gredilla and Titsias), or `gpRegression.with({ noise: { kernel } })`.
      Not used by a figure yet (non-Gaussian likelihood note text only).
- [ ] **svgp natural-gradient step on Student-t.** Report, not a sketch: `svgp` with `likelihood: { kind: 'studentT',
df: 30, scale: 0.15 }`, `natural: true`, `naturalRate: 0.5` diverges on 33 points (RMSE 12.8 against the truth),
      while 0.2 × 100 steps converges for every ν. An adaptive or damped natural step would remove the need to tune it.
      Seen in non-gaussian-likelihood-gaussian-processes/likelihoods.stage.ts.

### dimensionality-reduction-1 (2026-12-11)

- [ ] **Principal component pursuit (robust PCA).** Sketch: `robustPca.with({ lambda?, tol, maxIter, solver: 'admm' |
'alm' })` in `omai-engine/decomposition`, fitting M = L + S by min ‖L‖_* + λ‖S‖₁ (Candès, Li, Ma and Wright;
      default λ = 1/√max(m, n)), params `{ low, sparse, rank, iterations, converged }`, plus a `robustPcaAlgorithm` for
      stepping. Used by robust-principal-component-analysis/RobustPcaVideo.tsx through pursuit.stage.ts. Stand-in:
      `principalComponentPursuit` in `_shared/low-rank.ts` (composed from `admm`, `proxNuclear`, `proxL1`).
- [ ] **Regularised CCA with directions.** Sketch: a `reg` (ridge κ on both within-view covariances, or a pair) option
      on `cca` and `canonicalCorrelations`, and a `canonicalDirections(x, y, { reg })` returning `{ a, b, correlations }`
      with unit-variance canonical variates (sklearn's CCA uses NIPALS; the closed form via (C + κI)^{-1/2} and an SVD is
      what the note derives). Used by canonical-correlation-analysis/CcaViews.tsx. Stand-in: `regularisedCca`,
      `ccaFromCovariances` in `_shared/cca.ts`.
- [ ] **Subspace angles.** Sketch: `subspaceAngles(a, b)` in `omai-engine/numerics/linalg` (scipy.linalg.subspace_angles):
      principal angles between the column spaces of a and b, from the singular values of Q_aᵀQ_b (with the sine form for
      small angles). Used by randomised-and-incremental-principal-component-analysis/IncrementalPcaAngle.tsx. Stand-in:
      `subspaceAngles` in `_shared/pca-studies.ts`.
- [ ] **Streaming PCA by Oja's rule.** Sketch: `ojaPca.with({ nComponents, rate, orthonormalise: 'qr' | 'none' })` with
      `partialFit` per batch (the stochastic subspace rule W ← W + η(x − Wy)yᵀ, y = Wᵀx), and an algorithm form for
      tracing. Used by IncrementalPcaAngle.tsx beside `incrementalPcaAlgorithm`. Stand-in: `ojaSubspace` in
      `_shared/pca-studies.ts`.
- [ ] **sparsePca component order.** Report, not a sketch: with a random start at α ≥ 0.6 the fitted components can
      come back out of variance order. Sorting by explained variance (and returning it in `params`) would remove the
      re-sort in sparse-principal-component-analysis/SparsePcaPath.tsx.

### clustering-2 (2026-12-11)

- [ ] **OPTICS ξ extraction.** Sketch: complete the `optics` estimator's TODO with `clusterMethod: 'xi' | 'dbscan'`,
      `xi`, `minClusterSize` and `predecessorCorrection` options (scikit-learn's `cluster_optics_xi`), params adding
      `{ clusterHierarchy: { start, end }[], labels }` in ordering positions and data rows, and a standalone
      `opticsXi(ordering, { xi, minSamples, minClusterSize })` that also returns the steep areas
      (`{ start, end, direction }[]`) for drawing. Used by optics/OpticsXi.tsx. Stand-in: `opticsXi`, `extendRegion` in
      `_shared/optics-xi.ts` (a port checked against scikit-learn's `_extend_region` cases and a hand-worked 1-D example).
- [ ] **Deep embedded clustering (DEC/IDEC).** Sketch, in `omai-engine/cluster`:
      `deepEmbeddedClustering.with({ nClusters, encoder: number[], pretrain: { steps, learningRate }, steps, learningRate,
power: 2, balance: true, targetEvery, gamma: 0 })` fitting an `mlp` autoencoder, k-means on the codes, then
      KL(P ‖ Q) with Student-t soft assignments (plus γ × reconstruction for IDEC); params `{ encoder, centres, q, labels }`,
      `predict`/`transform` verbs and an algorithm form whose states carry the codes and centres for tracing. Also
      `studentTAssignments(z, centres, nu)` and `decTarget(q, { power, balance })` as functions. Used by
      deep-clustering/DecTraining.tsx through dec.stage.ts. Stand-in: `decRun`, `softAssign`, `targetOf` in
      `_shared/deep-clustering.ts` (composed from `mlp`, `functional`, `adam`, `valueAndGrad`, `kMeans`).
- [ ] **Collapsed Gibbs sampling for Dirichlet process mixtures.** Sketch, in `omai-engine/mixture`:
      `dpMixtureGibbs.with({ alpha, base: normalWishart({ mean, kappa, dof, scale }), sweeps, burnIn })` (Neal 2000,
      algorithm 3) returning label samples, the posterior of the number of clusters and a co-clustering matrix, with an
      algorithm form for stepping one reassignment at a time. Not used by a figure yet (bayesian-and-dirichlet-process-mixtures
      text only); no stand-in.

### manifold-learning-1

Found while building the manifold-learning figures (Part V, unsupervised learning). Stand-ins live in
`content/notes/part-5-learning-paradigms/unsupervised-learning/manifold-learning/_shared/`.

- [ ] **Eigenvalues from the spectral embeddings.** `diffusionMap` and `spectralEmbedding` return only the embedding.
      Sketch: add `eigenvalues: number[]` (the kept lambda_l, and lambda_0) to their fitted params, and for `diffusionMap`
      also `psi` (the unscaled right eigenvectors), so any diffusion time t is `lambda^t psi` without refitting. Used by
      diffusion-maps/DiffusionCircle.tsx (stand-in `diffusionSpectrum` in `_shared/diffusion.ts`, two fits at t = 1 and 2
      and their ratio) and laplacian-eigenmaps/HeatKernelRoll.tsx.
- [ ] **Heat-kernel weights on the neighbour graph.** `spectralEmbedding` offers 0/1 k-nearest-neighbour connectivity or
      a dense RBF, not Belkin and Niyogi's heat kernel restricted to the graph. Sketch: `affinity: 'heat'` with
      `heatWidth: number` (w_ij = exp(-|x_i - x_j|^2 / heatWidth) on the symmetrised kNN edges), or
      `affinityMatrix(x, 'nearest_neighbors', { nNeighbors, heatWidth })`. Used by laplacian-eigenmaps/HeatKernelRoll.tsx
      (stand-in `heatEigenmaps` in `_shared/graphs.ts`: neighbourEdges, eigh of D^-1/2 W D^-1/2).
- [ ] **Geodesic distances on a disconnected graph.** `geodesicDistances` (and so `isomap`) throws when the
      neighbour graph is disconnected, so a figure cannot show what too small a k does. Sketch:
      `geodesicDistances(x, k, { disconnected: 'throw' | 'infinity' })` returning Infinity for unreachable pairs plus
      `components: number`, and the symmetrised (deduplicated) edge list. Used by isomap/IsomapSpiral.tsx and
      locally-linear-embedding/ReconstructionWeights.tsx (stand-ins `neighbourGraph`, `graphDistances`,
      `componentCount` in `_shared/graphs.ts`, on graph/floydWarshall and connectedComponents).
- [ ] **UMAP's directed memberships.** `fuzzySimplicialSet` returns the symmetrised weights, sigmas and rhos, not the
      directed memberships w(j | i) or the neighbour lists. Sketch: add `directed: { indices: number[][]; weights:
number[][] }` (row i: its k - 1 neighbours and exp(-(d - rho_i) / sigma_i)). Used by
      uniform-manifold-approximation-and-projection/FuzzyMembership.tsx (stand-in `umapView` in
      `_shared/neighbourhoods.ts`, recomputing them from neighbourEdges, sigmas and rhos).
- [ ] **Perplexity calibration as a traced algorithm.** `conditionalProbabilities` returns only the final beta.
      Sketch: `perplexityCalibrationAlgorithm(sqdistRow, perplexity)`, one bisection step per step, observing beta, the
      entropy and the bracket, so a figure can walk the search. Not used by a figure yet (the t-SNE note's worked bisection
      was computed offline).

### generative-classifiers-1 (2026-12-11)

- [ ] **Mixture discriminant analysis (Hastie and Tibshirani 1996).** Sketch, in `omai-engine/learn` beside
      `discriminantAnalysis`: `mixtureDiscriminant({ subclasses: number | number[], covariance: 'shared' | 'class' |
'subclass', maxIter, tol, nInit, regCovar })`, an iterative estimator whose fit is EM with the E-step restricted to
      the subclasses of each row's own class (shared covariance: a tied `gaussianMStep` over all K·R components). Params
      `{ classes, priors, weights[k][r], means[k][r][d], covariances, logLikelihood }`; verbs `predict`, `predictProba`
      (subclass responsibilities summed per class), `subclassProba`, `transform` (reduced-rank MDA, optional
      `nComponents`), and an algorithm form logging the log-likelihood per step. Used by
      mixture-discriminant-analysis/MdaRegions.tsx. Stand-in: `mixtureDiscriminant`, `mdaPredictProba` in
      `generative-classifiers/_shared/mda.ts` (composed from `kMeans`, `componentLogDensities`,
      `normaliseLogDensities`, `gaussianMStep`; with one subclass per class it reproduces `discriminantAnalysis`'s LDA
      errors exactly).
- [ ] **discriminantAnalysis: Friedman's weighting and a diagonal target.** Report and small sketch: `mix` is the
      convex blend of covariances (Hastie, Tibshirani and Friedman's form). Friedman (1989) blends scatter matrices weighted
      by class sizes, `((1 − λ)S_k + λS) / ((1 − λ)n_k + λn)`; an option `mixWeighting: 'convex' | 'scatter'` would give
      both. A `shrinkageTarget: 'identity' | 'diagonal'` option would make the γ = 1 end Gaussian naive Bayes. Not used by
      a figure yet (regularised-discriminant-analysis mentions both in prose).
- [ ] **gaussianClasses: cost of `truth.bayesError`.** Report: reading the Monte Carlo Bayes error costs about 0.4 s
      per call at d = 60 (also when equal covariances are passed as a `[k, d, d]` stack), several times the cost of the
      sample and of fitting LDA and QDA to it. A
      study that reads it per replicate spends most of its time there (`_shared/dimension.stage.ts` now reads it once per
      dimension). Caching it per (means, covariances, weights), or a `bayesErrorSamples` option, would help.

### trees-and-ensembles-3 (2026-12-11)

- [ ] **Monotone and interaction constraints in the boosting growers.** Sketch: `monotoneConstraints?: (-1 | 0 | 1)[]`
      and `interactionConstraints?: number[][]` on `gradientBoostingRegressor/Classifier` and the histogram boosters, as
      XGBoost and LightGBM do: a split on a constrained feature is admitted only when the clipped child values keep the
      required order, the children inherit bounds at the midpoint, and leaf values are clipped to their node's bounds. Also
      export `boostingEstimator` and its `GrowerFactory` publicly (they sit in `ensembles/_boosting` but no index
      exports them), so a figure can plug in its own grower. Used by
      monotone-constraints-in-boosting/MonotoneDemand.tsx. Stand-in: `monotoneTree`, `monotoneBoosting` in
      `trees-and-ensembles/_shared/monotone.ts` (an exact-search squared-error grower with the constraint, boosted by its
      own loop and revived through `gradientBoostingRegressor().revive`; unconstrained it matches the engine booster to
      1e-17).
- [ ] **A non-negative (or convex) final estimator for stacking.** Sketch: `stackingRegressor({ estimators,
finalEstimator: 'nnls' | 'convex' | Estimator, cv })`, or a `positive: true` option on `linearModel` (as
      scikit-learn's `LinearRegression(positive=True)`), plus a `blend: { holdout }` mode and the out-of-fold matrix Z
      in the fitted params. The current default final estimator is a depth-2 tree. Used by stacking/StackingWeights.tsx.
      Stand-in: `stackingWeights`, `stackingStudy` in `trees-and-ensembles/_shared/stacking.ts` (composed from
      `crossValPredict`, `kFold`, `nnls` and `lsqLinear`).
- [ ] **Oblique and soft decision trees.** Sketch: `obliqueTreeClassifier({ maxDepth, splitter: 'logistic' | 'oc1' })`
      with node directions `w[k]` and thresholds in the params, and `softTreeClassifier/Regressor({ depth, temperature,
anneal?, optimiser })` fitting every gate and leaf jointly by gradient (a hierarchical mixture of experts with
      constant leaves), with `reach(x)` returning the leaf-reach probabilities and `harden()` returning the T → 0 tree.
      Used by oblique-and-soft-decision-trees/ObliqueSoftTrees.tsx. Stand-in: `obliqueTree`, `softTree`,
      `treeProbability` in `trees-and-ensembles/_shared/oblique.ts` (logistic splits by `linearModel`, the soft tree by
      `lbfgs` with autodiff and `binaryCrossEntropy`).
- [ ] **Bayesian additive regression trees.** The `trees/bayesian` module samples one tree; it has no sum-of-trees
      sampler and its leaf models are only normal-gamma and Dirichlet. Sketch: `bart({ trees: 200, k: 2, nu: 3, q: 0.9,
alpha: 0.95, beta: 2, burn, draws, rules, moves })` as an estimator whose fit runs backfitting MCMC (per tree: a
      grow/prune/change/swap Metropolis–Hastings step with the leaf means integrated out, then normal leaf draws; then an
      inverse-gamma σ² draw), with params holding the kept draws, `predict` the posterior mean, `predictDraws` the draws,
      `sigmaTrace`, `variableCounts`, and a probit option for classification; plus a `normal-known-variance` leaf model
      for `trees/bayesian`. Used by bayesian-additive-regression-trees/BartPosterior.tsx. Stand-in: `bart`,
      `bartStudy` in `trees-and-ensembles/_shared/bart.ts` (on `quantileRules`, `treePrior`, `logLeaf`, `logSplit`,
      `defaultMoves`, `chi2` and keyed normal, gamma and uniform draws; one feature only).

### statistical-methods-1 (2026-12-11)

- [ ] **Grubbs' test and the generalised ESD test.** `omai-engine/stats/tests` has no outlier tests. Sketch:
      `grubbsTest(x, { alpha = 0.05, alternative: 'two-sided' | 'greater' | 'less' }): TestResult & { index, critical }`
      (G = max |xᵢ − x̄|/s against (n − 1)/√n · √(t²/(n − 2 + t²)), t the 1 − α/(2n) quantile of Student's t on n − 2
      degrees of freedom) and `generalisedEsd(x, { maxOutliers, alpha }): { statistics, criticals, removed, outliers }`
      (Rosner 1983: the largest j with R_j > λ_j). Used by grubbs-test/GrubbsCurve.tsx. Stand-in: `grubbsTest`,
      `grubbsStatistic`, `grubbsCritical`, `generalisedEsd` in
      `anomaly-detection/statistical-methods/_shared/statistical-outliers.ts` (on `mean`, `std` and `studentT`).
- [ ] **Histogram-based outlier score (HBOS).** The `anomaly` entry point's doc comment lists "histogram-based outlier
      scores" and "classical and robust z-scores", but no such export exists in 0.1.14. Sketch: `hbos({ bins = 'sqrt' |
number, dynamic = false, floor = 0.5 })` as an outlier estimator with `OutlierVerbs` (static equal-width or
      equal-count bins per feature, heights normalised to the tallest bin, score Σⱼ −log hⱼ(xⱼ), a floor for empty bins and
      values beyond the range), with per-feature contributions in the exposition. Used by
      histogram-based-and-copula-outlier-scores/MarginalVersusJoint.tsx. Stand-in: `hbosScorer` in the same `_shared`
      module (on `histogram`).
- [ ] **ECOD and COPOD.** Sketch: `ecod()` (alias `copod`) as an outlier estimator: per feature the left and right
      empirical tail probabilities #{X ≤ z}/n and #{X ≥ z}/n (a new point counted as one more observation), the sign of
      the skewness, and the score max(−Σ log left, −Σ log right, −Σ skewness-chosen) (Li et al. 2020, 2022), with a
      `dimensionalScores(x)` verb returning the per-feature terms. Used by the same figure. Stand-in:
      `tailProbabilityScorer` in the same `_shared` module (on `ecdf` and `skewness`).
- [ ] **Doc mismatch:** `returnLevel(fitGpd(excesses), period, { kind: 'gpd', rate })` returns the level above the
      threshold (an excess) when the fit's location is 0; fitting the values above t with `{ threshold: t }` gives the
      score itself. A line in the `returnLevel` doc comment would save the confusion. `potThreshold` agrees with the
      closed form exactly.

### multi-task-and-meta-learning-2 (2026-12-11)

- [ ] **Neural processes.** No amortised meta-learner over function draws. Sketch in `omai-engine/nn` (or a meta
      folder): `conditionalNeuralProcess({ xDim, yDim, hidden, representation, aggregate: 'mean' | 'attention', key })` →
      a model with `apply(params, context: { x, y }, targets: x) → { mean, std }`, a `neuralProcessLoss` (Gaussian NLL of
      all targets given a random context prefix; ELBO for the latent variant), and a fit loop over a task sampler. Pair it
      with a dataset `gpFunctionTasks({ kernel, noise, range, n })` → `sample(key) → { x, y }` (functions drawn from a GP
      prior at random inputs), the standard neural-process benchmark (Garnelo et al. 2018; Kim et al. 2019). Used by
      bayesian-meta-learning/NeuralProcess.tsx through `neural-process.stage.ts`. Stand-in: `sampleGpTask`, `networks`,
      `trainNeuralProcess`, `predictNeuralProcess` in `multi-task-and-meta-learning/_shared/neural-process.ts` (engine
      `rbfKernel`, `gram`, `choleskyJitter`, `mlp`, `gaussianNll`, `adam`; the exact posterior is `gpRegression`).
- [ ] **Regularised (soft-sharing) multi-task regression.** `multiTaskLasso` exists, but not the Evgeniou-Pontil
      model w_t = w₀ + v_t with penalty λ₁ Σ‖v_t‖² + λ₂‖w₀‖². Sketch in `omai-engine/linear`:
      `multiTaskRidge({ lambdaTask, lambdaShared, fitIntercept })` → `fit({ x, y, task })` with per-task coefficients,
      the shared coefficients and a `path(lambdas)`. Used by multi-task-learning/SoftSharing.tsx. Stand-in:
      `softSharingSlopes` in `_shared/soft-sharing.ts` (one engine `ridgeSolve` on an augmented design; the
      empirical-Bayes λ₁ comes from the engine `mixedModel`, whose BLUPs it reproduces).
- [ ] **Prototype classifier with distance softmax.** `nearestCentroid` standardises by the pooled within-class
      standard deviation, so its `predictProba` is not the prototypical-network softmax over −‖z − c_k‖² and it has no
      cosine metric. Sketch in `omai-engine/learn`: `prototypeClassifier({ metric: 'sqeuclidean' | 'cosine', scale })`
      with `predictProba` = softmax(−scale · d(z, c_k)). Used by metric-based-few-shot-learning/PrototypeEpisode.tsx.
      Stand-in: `prototypes`, `classProbabilities` in `_shared/prototypes.ts` (engine `pairwiseDistances`, `softmax`,
      `makeBlobs`).

### classification-1 (2026-12-11)

- [ ] **Bayesian logistic regression (Laplace).** No estimator returns a posterior over logistic-regression weights
      or a moderated predictive. Sketch in `omai-engine/linear`: `bayesianLogistic({ priorVariance | priorPrecision,
fitIntercept, interceptPriorVariance, approximation: 'laplace' })` → params `{ mean, covariance, precision,
logEvidence }` (mode by the binomial GLM with alpha = 1/(n v), precision Xᵀ S X + I/v at the mode, Laplace
      evidence −E(ŵ) + (d/2) log α − ½ log|A|), verbs `latentMoments(x) → { mean, variance }`,
      `predictProba(x, { method: 'probit' | 'monteCarlo' | 'plugin', draws?, key? })` and `sample(key, count)`; a
      diagonal-precision option for many features. Used by bayesian-logistic-regression/LaplacePredictive.tsx. Stand-in:
      `laplaceLogistic`, `latentMoments`, `moderatedProbability`, `posteriorDraws`, `monteCarloProbability` in
      `classification/_shared/bayesian-logistic.ts` (engine `linearModel`, autodiff `hessian`,
      `binaryCrossEntropyWithLogits`, `inv`, `multivariateNormal`, `expit`).
- [ ] **Gaussian average of the logistic function.** Sketch in `omai-engine/numerics/special`:
      `logisticNormalMean(mean, variance, { method: 'probit' | 'quadrature' })`, E[σ(a)] for a ~ N(μ, s²), by MacKay's
      σ(μ / √(1 + π s² / 8)) or Gauss–Hermite. The GP classifier computes the same average internally. Stand-in:
      `moderatedProbability` in the same module.
- [ ] **Two-class boundary of discriminant analysis.** `linearDiscriminant().fit` keeps one discriminant per class
      (`coef` `[2][d]`), so the two-class boundary needs `coef[1] − coef[0]`; scikit-learn reports the single row of
      the log-odds. A `boundary: { coef, intercept }` field (or binary `coef` `[1][d]`) would match. The site reads it
      off `decisionFunction` at three points (`classification/_shared/linear-classifiers.ts`).

### nearest-neighbours-1 (2026-12-11)

- [ ] **Hart's condensed nearest neighbour, symmetric and traced.** `learn/preprocessing.condensedNearestNeighbour`
      is imbalanced-learn's one-sided form: each edited class is condensed against the whole minority class (on 200
      two-moons points, `'auto'` keeps 113 rows, all 100 of the minority), and with `samplingStrategy: 'all'` it keeps 14
      rows (1 of class 0) on which 1-NN misclassifies 63 training points, so it is not Hart's consistent store; it also
      returns only the kept rows. Sketch in `omai-engine/learn`:
      `hartCondensing(data, { order?, key?, nNeighbors = 1, maxPasses })` → `{ store: number[], steps: { row, added,
pass }[] }`, Hart's 1968 rule (store seeded with the first row of the order; passes add each row the k-NN rule on
      the store misclassifies; stop after a pass that adds none), ideally as a traced `Algorithm` whose tape records
      the examined row and the store size per step. Used by
      nearest-neighbour-regression-and-condensing/CondensingWalk.tsx. Stand-in: `hartCondensing` in
      `supervised-learning/nearest-neighbours/_shared/neighbours.ts` (engine `neighbourIndex`, `Generator.permutation`).

### programmatic-weak-supervision-1 (2026-12-11)

- [ ] **Dependent labelling functions and fixed parameters in `datasets.labellingFunctions`.** The generator draws
      accuracies and coverages uniformly from ranges, and its only dependence is `duplicates` (exact copies of function 0).
      Figures need (a) given per-function `accuracies` and `coverages` arrays, and (b) partial dependence: knob
      `copies: { from, to, probability }[]`, where function `to` repeats function `from`'s vote with that probability and
      otherwise votes independently (the truth gains each function's realised accuracy and the dependent pairs). Used by
      label-model-estimation/LabelModelDemo.tsx (accuracy ladder, one partly copied function) and
      labelling-with-language-models/PromptLabellers.tsx (two prompts, one repeating the other with probability ρ).
      Stand-ins: `simulateVotes` and `promptLabellers` in
      `weak-supervision/programmatic-weak-supervision/_shared/lf-simulation.ts` (engine `Generator`, `keyFromPath`).
      data-programming/AgreementIdentity.tsx uses the generator as it is.

### density-and-distance-methods-1 (2026-12-11)

- [ ] **Density-model outlier detector.** The anomaly module has neighbour, isolation and statistical detectors but no
      detector on a fitted density. Sketch in `omai-engine/anomaly`: `densityDetector({ model: 'kde' | 'gaussianMixture',
nComponents?, covarianceType?, bandwidth?, contamination, leaveOneOut = true, nInit?, key? })`, an iterative
      outlier estimator whose training scores are `-log p` (leave-one-out for the kernel estimate, so a training point's
      own kernel does not set a floor under its density) and whose `scoreSamples` scores new rows, thresholded by
      `contaminationThreshold`, with the `OutlierVerbs` of the other detectors. Needs, in `omai-engine/stats`,
      `GaussianKde.logpdfLeaveOneOut()` → `Tensor [n]` for the training rows. Used by
      density-model-anomaly-detection/LikelihoodThreshold.tsx. Stand-in: `fitDensityScore` in
      `anomaly-detection/density-and-distance-methods/_shared/densityModel.ts` (engine `gaussianMixture`, `gaussianKde`,
      `contaminationThreshold`, `flagOutliers`, `multivariateNormal` for the own-kernel term removed from each training row).

### prediction-with-expert-advice-1 (2026-12-11)

- [ ] **Optimistic multiplicative weights in games.** `multiplicativeWeightsAlgorithm` has no optimistic variant.
      Sketch in `omai-engine/games`: an `optimistic: boolean` option of `multiplicativeWeightsAlgorithm` /
      `multiplicativeWeights` (or `optimisticMultiplicativeWeightsAlgorithm(game, { learningRate, initialStrategies })`)
      that plays softmax(eta (U_t + u_t)), U_t the cumulative action values and u_t the latest round's values (Rakhlin and
      Sridharan 2013; Syrgkanis et al. 2015), with the same `NoRegretState` and tape; its last iterate converges in
      two-player zero-sum games with an interior equilibrium (Daskalakis and Panageas 2019), where plain MWU spirals
      outwards. Used by online-learning-in-games/NoRegretDynamics.tsx. Stand-in: `optimisticHedgeAlgorithm` in
      `online-learning/prediction-with-expert-advice/_shared/games.ts` (engine `actionValues`).
- [ ] **Fixed-share rate convention (doc only).** `fixedShare` mixes w = (1 - a) v + a (1 - v) / (N - 1) (Herbster and
      Warmuth's form); Cesa-Bianchi and Lugosi's p = alpha / N + (1 - alpha) v is the same rule at a = alpha (N - 1) / N.
      A line in the doc comment giving the conversion would help readers of either text. The site converts with
      `engineShareRate` in the same `_shared/experts.ts`.

### kernel-methods-2 (2026-12-11)

- **`brownianKernel` (Wiener kernel).** `kernels` has no k(x, x′) = min(x, x′). Sketch: `brownianKernel({ variance?,
origin? })` on one-dimensional rows `[n, 1]`, k(x, x′) = σ² min(x − c, x′ − c) for x, x′ ≥ c (throws `domain`
  below the origin), diag σ²(x − c); optionally `brownianBridgeKernel` (min(x, x′) − x x′ on [0, 1]). Its RKHS is
  {f : f(0) = 0, ∫ f′² < ∞}, the standard worked example of an RKHS norm. Used by
  reproducing-kernel-hilbert-space/MinNormInterpolant.tsx and representer-theorem/OrthogonalComponent.tsx. Stand-in:
  `brownianKernel` in `kernel-methods/_shared/kernels.ts` (`defineKernel` with `minimum`).
- **Tree kernels.** `kernels/structured` has string, set and graph kernels but none between trees. Sketch:
  `subsetTreeKernel(a: Tree[], b?: Tree[], { lambda, normalise })` (Collins and Duffy 2001, the recursion over
  matching productions, O(|T₁||T₂|)) and `partialTreeKernel` (Moschitti 2006), with `Tree = { label: string;
children: Tree[] }`. Described in kernels-for-structured-data; no stand-in (no figure uses it yet).
- **Random walk and shortest-path graph kernels.** Only the Weisfeiler-Lehman subtree kernel compares whole graphs.
  Sketch: `randomWalkKernel(a: Graph[], b?, { decay, nodeLabels?, method: 'fixed-point' | 'sylvester' | 'cg' })`,
  1ᵀ(I − γ A×)⁻¹1 on the direct product graph (Vishwanathan et al. 2010), and `shortestPathKernel(a, b?, { nodeLabels?
})` (Borgwardt and Kriegel 2005, Floyd–Warshall then a delta kernel on (length, end labels)). Described in
  kernels-for-structured-data; no stand-in.

### continual-learning-1 (2026-12-11)

Stand-ins in `content/notes/part-5-learning-paradigms/online-learning/continual-learning/_shared/continual.ts` (run in
the worker by `continual-runs.stage.ts`); figures EwcAccuracyMatrix, ReplayBufferSize, FrozenBackbone.

- **`continualRun(model, stream, { method, scenario, epochs, batchSize, optimizer, key, ... }) => { matrix, acc, bwt,
forgetting }`** (`omai-engine/learn` or `nn`): train one module on a task stream in turn with `fit` and return the
  accuracy matrix R[i][j]. Methods as a slot: `finetune`, `joint` (cumulative data), `ewc` (online, `{ lambda, gamma,
fisherRows }`), `si`, `lwf`, `replay` (`{ perClass | size, fill: 'random' | 'reservoir' | 'herding' }`), `der`,
  `agem`. Scenarios: `task` (loss and arg-max over the task's units), `domain`, `class`. The site version supports
  finetune, joint, online EWC and replay; the survey named this export as existing in aifn and it is missing in omai.
- **`diagonalFisher(apply, params, x, { labels: 'sampled' | 'expected' | 'observed', key, outputs? }) => Params`**
  (`omai-engine/optim` beside `empiricalFisher`): the diagonal of the Fisher of a classifier as a parameter tree,
  E_x E_{y~p} (d log p(y|x)/d theta)^2, without forming the d x d matrix `empiricalFisher` returns (the site loops over
  rows with `grad`; a per-example-gradient path via `vmap` would be faster). Used by EWC, natural-gradient and
  Laplace notes.
- **Task streams** (`omai-engine/datasets` modifiers): `splitClasses(data, { perTask, testShare, key })` and
  `permutedInputs(data, { tasks, perTask, key })` (split and permuted MNIST style streams from any classification
  dataset, e.g. `digits`), returning `{ tasks: { xTrain, yTrain, xTest, yTest, classes }[] }`.
- **`nearestCentroid` partial fit**: an `update(fitted, { x, y })` that adds classes or folds new rows into running
  means, for class-incremental prototypes without refitting on stored data (the site fits once per task and merges
  the centroids, `continual-learning-with-pretrained-models`). Likewise a ridge head from accumulated statistics
  (`G = sum h h^T`, `C = sum h y^T`) for RanPAC-style heads.

### deep-one-class-methods-1 (2026-12-11)

Stand-ins in `content/notes/part-5-learning-paradigms/anomaly-detection/deep-one-class-methods/_shared/`.

- **`oodScores(logits, features?, reference?, { k }) => { msp, energy, maxLogit, mahalanobis, knn }`**
  (`omai-engine/anomaly`): out-of-distribution scores of a trained classifier, each oriented so that larger means
  "more likely out of distribution": `1 - max softmax`, the energy `-logsumexp(logits)` (with an optional
  temperature T, `-T logsumexp(logits / T)`), `-max logit`, the class-conditional Mahalanobis distance
  `min_k (h - mu_k)^T Sigma^{-1} (h - mu_k)` with a shared shrunk covariance, and the distance to the k-th nearest
  normalised training feature. A companion `oodReference(features, labels, { covariance: 'ledoit-wolf' | 'empirical'
})` returns `{ means, precision, bank }`. Site version: `outOfDistribution.ts` (`oodScores`, `featureReference`),
  composed from `softmax`, `logsumexp`, `covarianceEstimator`, `squaredMahalanobis` and `kNearest`; used by
  `out-of-distribution-detection` (OodScores figure, `ood.stage.ts`). An `outlierExposureLoss(logitsAux)` (cross-entropy
  to the uniform distribution, `logsumexp - mean` per row) in `omai-engine/losses` would remove the inline form.
- **`deepSvdd({ hidden, bias: false, objective: 'one-class' | 'soft-boundary', nu, centre: 'initial-mean' | 'learned',
weightDecay, eta?, labelled? })`** (`omai-engine/anomaly`, on the trainer base): Deep SVDD (Ruff et al. 2018) and
  Deep SAD (Ruff et al. 2020, the `eta` term on labelled anomalies) with the centre fixed at the mean of the initial
  embeddings (coordinates near zero pushed to +-eps), the soft-boundary radius set to the (1 - nu) quantile after a
  warm-up, and readouts of the embeddings and the score field for playback. Site version: `deepOneClass.ts` (`initNet`,
  `train`) hand-writes the backward pass and Adam for a 2-16-16-2 ReLU network so that the figures can retrain in the
  main thread on every drag; used by `deep-support-vector-data-description` and
  `deep-semi-supervised-anomaly-detection`.

### online-transfer-learning-1 (2026-12-11)

Stand-ins in `content/notes/part-5-learning-paradigms/transfer-and-meta-learning/online-transfer-learning/_shared/`.

- **`ella(options) -> { update(task), code(task), basis }`** (`omai-engine/learn`, beside the multi-task lasso): the
  efficient lifelong learning algorithm (Ruvolo and Eaton 2013). Options `{ basis: k, mu, lambda, init: 'random' |
'firstTasks', key }`; `update({ thetaHat, hessianHalf })` or `update({ x, y, loss })` (fits the single-task
  optimum and D_t itself for squared and logistic loss) computes the lasso code s_t on the current basis and re-solves
  vec(L) from the accumulated sums of kron(s s^T, D) and vec(D thetaHat s^T); `code(task)` codes a new task without
  updating; `basis` returns L (d x k). Stand-in: `ella.ts` (`ellaStudy`, squared loss only, lasso and ridge through
  `linearModel`, the system through `kron` and `linalg.solve`). Used by `lifelong-and-continual-transfer`
  (EllaForwardTransfer).
- **`testTimeAdapt(model, stream, { method: 'source' | 'bn' | 'bnPrior' | 'tent', optimizer, steps, params:
'norm' | (path) => boolean, priorStrength N, key })`** (`omai-engine/nn`, beside `fit`): predict a stream of
  unlabelled batches with a trained module, re-estimating batch-normalisation statistics per batch (`bn`), mixing
  them with the running statistics as N pseudo-samples (`bnPrior`, Schneider et al. 2020), or adding Tent's
  entropy-minimisation steps on the selected parameters (`tent`); returns per-batch predictions, mean entropies and
  the adapted parameters. `bnPrior` needs a way to apply `BatchNorm1d`/`2d` with a mixture of running and batch
  statistics (an `ApplyContext` option such as `statistics: { prior: N }`), which the module lacks. Stand-in:
  `test-time-adaptation.ts` (`runStream`, from `valueAndGrad`, `entropy`, `adam`, `applyUpdates` and the module's
  `train`/`buffers` context; no `bnPrior`). Used by `test-time-adaptation` (TentAdaptation).
- **Image corruptions** (`omai-engine/data` modifiers, beside the augmentations): a keyed `corruptImages(x, { kind:
'gaussianNoise' | 'contrast' | 'brightness' | 'gaussianBlur' | 'defocus' | 'pixelate' | ..., severity: 1..5, shape:
[H, W] })` in the style of ImageNet-C, so distribution-shift figures share one severity scale. The site composes
  contrast, noise (`normal`) and box blur (`vision.blur`) on the 8 x 8 digits in `corrupt`.

### recognition-1 (2026-12-11)

Stand-ins in `content/notes/part-7-application-domains/computer-vision/recognition/_shared/`.

- **`setMatching(truths, predictions, { classWeight, l1Weight, giouWeight, format, imageSize? }) => { rowInd, colInd,
costs }`** (`omai-engine/vision`, beside `matchAnchors`): DETR's Hungarian matcher (Carion et al. 2020): the cost
  of truth i and prediction j is `-classWeight p_j(c_i) + l1Weight |b_i - b_j|_1 - giouWeight GIoU(b_i, b_j)` with
  boxes in image fractions, solved by `linearSumAssignment`, returning the matched pairs and each term of every pair's
  cost (for display). A companion `setPredictionLoss(logits, boxes, truths, matching, { noObjectWeight: 0.1 })` in
  `omai-engine/losses` (cross-entropy over K + 1 classes with the "no object" class down-weighted, L1 and GIoU loss on
  matched pairs) would let a DETR head train with `fit`. Site version: `set-matching.ts` (`matchSlots`), composed from
  `boxConvert`, `generalizedBoxIou` and `linearSumAssignment`; used by `object-detection` (SetMatching figure).
- **`crossEntropy(logits, target, { axis })`** (`omai-engine/losses`): a class axis for dense prediction, as
  `torch.nn.functional.cross_entropy` takes `[N, C, H, W]` scores with `[N, H, W]` targets. Today the classes must be
  last, so the segmentation figure transposes `[N, K, H, W]` to `[N, H, W, K]` inside the loss
  (`pixel-segmentation.ts`, `semantic-segmentation` PixelLabelling figure).

### interpretability-1 (2026-12-11)

Stand-in in `content/notes/part-8-practice/trustworthy-machine-learning/interpretability/_shared/credit-anchors.ts`.

- **Anchor search exposition** (`omai-engine/explain`, `anchorsAlgorithm`): the state keeps only the kept beam as
  `{ rule, hits, pulls }`, so a figure that shows the search must recompute what the engine already has inside. Ask:
  `AnchorState.bounds: { lower, upper }[]` (the explained point's bin per feature, fixed at the start), each
  `AnchorArm` with its `coverage` and its KL `lower`/`upper` precision bounds at the level used, and
  `AnchorState.candidates` (every candidate of the round with its tally, not only the `beamSize` kept), plus an
  exported `anchorPredicates(state)` that turns any arm into `{ feature, lower, upper }[]`. Today the site repeats
  the quartile bins with `quantile`, the coverage on the training rows and the bounds with `klInverse`/`klInverseLower`
  at the first-round level `log(1.1 d / delta) / n` (`anchorTrace`); used by `anchors` (AnchorSearch). A
  `categorical` option (feature indices whose predicates are equality on the code, not quantile bins) would also stop
  binary features producing vacuous bins such as `foreign worker in {no, yes}`.

### augmentation-principles-2 (2026-12-11)

Stand-in in `content/notes/part-3-data/data-centric-learning/augmentation-and-synthetic-data/augmentation-principles/_shared/ssl-corpus-curation.ts` (`curate`, `evenAllocation`).

- **`hierarchicalKMeans(x, { levels: number[], resample?: { steps, perCluster } }, key) => { centres: number[][][],
labels: number[][], parents: number[][] }`** (`omai-engine/cluster`): Vo et al. (2024) data curation for
  self-supervised pretraining. Level 1 runs k-means on the rows, level t runs k-means on the centres of level t - 1;
  `resample` adds the resampling-clustering steps (k-means on the `perCluster` points nearest each centre, then
  reassignment), which move the top-level centres towards the uniform distribution over the data support. Returns the
  centres and row labels at every level and each node's parent. Today the site runs two plain levels (60, then 12
  clusters) with `kMeans` and no resampling.
- **`balancedClusterSample(tree, size, key) => number[]`** (`omai-engine/cluster` or `omai-engine/data`): Vo et
  al.'s hierarchical sampling: split `size` evenly over the top-level clusters, then over each one's children, down
  to the rows, taking a small cluster whole and sharing what it leaves among the rest (water filling), without
  replacement. The flat case (one level) is the same call on a one-level tree. Used by `self-supervised-data-design`
  (CorpusCuration).

### physics-informed-networks-2 (2026-12-11)

Stand-in in `content/notes/part-6-neural-architectures/scientific-machine-learning/physics-informed-networks/_shared/variational.ts` (`trainVariational`, `interfaceProblem`), trained with `fit` (objective, Adam then L-BFGS phases, readouts). Extends TR-3 (`pinnTraining`); used by `variational-and-domain-decomposition-physics-informed-networks` (InterfaceComparison).

- **`weakResidualLoss(u, { flux, source, tests, rule }) => Value`** (`omai-engine/losses`, next to `pdeResidualLoss`): the
  VPINN loss (Kharazmi, Zhang and Karniadakis 2019; hp-VPINN 2021) for a divergence-form equation −div(flux(x, u, ∇u))
  = source: for test functions `tests` (callables returning values and gradients, or a precomputed `[K, n]` table at
  the rule's nodes) and a quadrature `rule` `{ nodes [n, d], weights [n] }`, the mean over k of
  (Σ w_i flux_i · ∇v_k(x_i) − Σ w_i source_i v_k(x_i))². Only first input derivatives of u. A helper
  `legendreTests(K, elements?)` for the hp-VPINN element-wise Legendre tests would make it one call.
- **`ritzEnergyLoss(u, { density, rule, boundary? }) => Value`** (`omai-engine/losses`): the deep Ritz loss (E and Yu
  2018), Σ w_i density(x_i, u_i, ∇u_i) plus β Σ u² on boundary points, with `rule` either fixed (Gauss) or a
  `(key) => rule` that draws fresh Monte Carlo points each step (scope.key in a `fit` objective).
- **`interfaceLoss(uLeft, uRight, points, { flux?, weight? }) => Value`** (`omai-engine/losses`): the cPINN/XPINN
  interface penalties between two subdomain networks at interface points: jump of u (or distance from the average),
  jump of the normal flux `flux(x, u, ∇u)`, and optionally jump of a residual. With `Parallel` branches this is all a
  decomposed physics-informed network needs; an `fbpinnWindow(subdomains, overlap)` returning sigmoid-product window
  functions (Moseley et al. 2023) would cover the overlapping variant.

### neuro-symbolic-learning-2 (2026-12-11)

Stand-in in `content/notes/part-5-learning-paradigms/logic-and-rule-learning/neuro-symbolic-learning/_shared/list-programs.ts`.

- **Neural-guided program enumeration** (`omai-engine/logic/synthesis`, beside ST-1's `stringVersionSpace`): a typed
  straight-line DSL and its enumerator, so DeepCoder-style search (Balog et al. 2017) is one engine call.
  `listDsl({ functions?: string[] })` (DeepCoder's 34 functions and lambdas, or a named subset: `sort`, `reverse`,
  `map(+1)`, `filter(>0)`, `scanl1(+)`, ...); `runProgram(dsl, program, input)`; `programAttributes(dsl, program):
number[]` (which functions appear); `enumeratePrograms(dsl, { maxLength, order: 'size' | { probabilities: number[] }
| { sortAndAdd: number[] } })` returning programs in search order (by size then function order; by the sum of the
  logits of the distinct functions used, which is the order of the attribute probability under independent attributes,
  ties by length; or DeepCoder's sort-and-add active sets) and `searchPrograms(dsl, examples, order, { budget })` =>
  `{ checked, program | null }` with an exposition record of the programs checked; and a dataset generator
  `programTasks(key, { dsl, length, examples, minimal, valueRange, listLength })` whose truth is the program and its
  attributes, discarding tasks with all-empty outputs and (with `minimal`) tasks a shorter program solves. The
  attribute predictor itself is already composable (`mlp` + `fit` + `binaryCrossEntropyWithLogits`, logits averaged
  over a task's examples). Used by `neural-program-synthesis` (GuidedSearch, `guided-search.stage.ts`); must reproduce
  the caption's medians (633 programs checked by size, 131 with the learnt prior, 3 with the true attributes, at 1000
  training tasks, 5 examples, 15 epochs, rate 0.02, seed 1) only if the site keeps its 12-function DSL.

### scientific-machine-learning-1 (2026-12-11)

- **Batched named-system fields.** `lotkaVolterraField`, `lorenzField`, `dampedPendulumField` and the other fields
  of `omai-engine/dynamics` split the state along axis 0, so they take one state `[n]` only. A field on states
  `[..., n]` (split on the last axis, as `sliceAxis(y, -1, i, i + 1)`) would let one `odeSolver` call integrate a
  batch of starts. Stand-ins: `pendulumField` (batched, used by `pendulumSamples`) in
  `content/notes/part-6-neural-architectures/scientific-machine-learning/structured-dynamics/_shared/mechanics.ts`
  (`hamiltonian-neural-network`). The Lorenz ensemble of `machine-learning-weather-forecasting`
  (`applications-of-scientific-machine-learning/_shared/lorenz-ensemble.ts`) keeps a plain-number Lorenz field
  because the tensor field is about 5 times slower (800 RK4 steps: 19.9 ms against 3.6 ms in node, same
  values; see P-10).

### value-based-methods-2 (2026-12-11)

- [ ] **Fitted Q-iteration (control).** `fittedQIterationAlgorithm<O>(transitions: Transition<O, number>[], options: {
nActions; features(o, a): number[]; fit(inputs, targets, iteration): Predictor; gamma?; tol? }): Algorithm<FqiState>`
      with state `{ predict?: Predictor; current: number[]; targets: number[]; delta: number; iteration: number }`, and a
      runner `fittedQIteration(transitions, options & { maxIter? })` returning `{ q(o, a), policy(o), iterations,
converged }`. It is `fittedQEvaluationAlgorithm` of `omai-engine/rl` with the target `r + gamma (1 - terminated)
max_a' Q_k(s', a')` in place of the average over a fixed target policy (Ernst, Geurts and Wehenkel 2005). Useful
      with it: `predictorOf(fitted)`, a fitted engine estimator's `predict` as a `Predictor` on rows (the site writes
      `(rows) => toArray(m.predict(rows)) as number[]` each time). Used by `fitted-q-iteration` (FittedQCartPole.tsx,
      through `fitted-q.stage.ts`). Stand-in: `fittedQIteration` and `greedyAction` in
      `content/notes/part-5-learning-paradigms/reinforcement-learning/value-based-methods/_shared/fitted-q.ts`. Must
      reproduce at the figure defaults (100 random CartPole-v1 episodes from `keyFromPath(1, 1)`, 2,097 transitions,
      gamma 0.95, 6 extra trees with minSamplesLeaf 5, 25 iterations) a greedy return near 364 at k = 25.
- [ ] **Leaf refresh for frozen tree structures (low priority).** `refitLeaves(fitted, data)` for
      `decisionTreeRegressor` and the forests: keep every split, recompute each leaf's mean from new targets. With it,
      fitted Q-iteration over totally randomised trees grown once is an averager and provably converges (Ernst et al.
      2005, section 4.3; Gordon 1995); the note states this but the figure does not show it.
- Done in 0.1.14 and swapped: the `wasserstein1(a, b)` asked for under value-based-methods-1 is `optim.wasserstein1d`
  with `uWeights`/`vWeights`; `ReturnDistribution.tsx` now calls it and the stand-in is deleted.

### other-generative-models-1 (2026-12-11)

Chapter index `autoregressive-generative-models` (new figure CausalLikelihood.tsx with `causal-fit.stage.ts`) and the
`_shared/` modules of `content/notes/part-6-neural-architectures/generative-models/autoregressive-generative-models/`.

- Done in the engine and swapped: the masked 2-D convolution asked for under autoregressive-generative-models-1 exists
  as `blocks.pixelCnnMask`, `blocks.MaskedConv2d` and `blocks.GatedMaskedConv`. `_shared/masked-convolution.ts` now
  takes its raster masks from `blocks.pixelCnnMask` (identical for k = 3, 5, 7, 9; the PixelCNN figure still reports
  21 seen and 3 blind pixels at k = 3 after 3 layers). `gatedKernels` stays: the figure counts paths through unit
  weights with no gates, which the trainable `GatedMaskedConv` does not expose.
- Still open, unchanged: the `madeMasks` orderings and degrees, and the masked-token parallel decoder
  (`maskedDecode`), both specified under autoregressive-generative-models-1.
- No gap: `_shared/lag-copy.ts` (lag-copy binary sequences with exact conditional entropies, engine `bernoulli` and
  `binaryEntropy`) and `causal-fit.stage.ts` (engine `blocks.CausalConv1d`, `Tanh`, `Conv1d`, `fit` with `adam`,
  `binaryCrossEntropyWithLogits`, `receptiveFieldSize`) are figure-specific compositions.

### diffusion-models-2 (2026-12-11)

- [ ] **Score distillation (SDS) and its variational form.** In `omai-engine/stochastic`, beside `guidedModel`:
  ```ts
  scoreDistillationGradient(model: DiffusionModel, schedule: NoiseSchedule, render: (params) => Value, params,
    key: Key, options?: { t?: number | [tMin, tMax]; weighting?: 'sigma2' | 'uniform' | ((t) => number);
    baseline?: boolean /* subtract the injected noise, default true */; fakeModel?: DiffusionModel /* VSD: replaces
    epsilon by a second model's prediction */ }): { gradient: ParamTree; t: number; residual: Value }
  scoreDistillation(options: { model, schedule, render, init: ParamTree, optimizer: GradientTransformation,
    steps: number, ... }): Algorithm<{ params, step }, 'sds/gradientNorm' | 'sds/time' | 'sds/render'>
  ```
  One step draws t and epsilon, forms x_t = alpha_t g(theta) + sigma_t epsilon, evaluates the model with no gradient
  through it, and pulls w(t) (eps_hat - epsilon) back through the renderer with `vjp` (Poole et al. 2023, eq. 3;
  variational score distillation of Wang et al. 2023 with `fakeModel`). Used by `score-distillation-sampling`
  (ScoreDistillation.tsx). Stand-in: `sdsTrace` and `sdsField` in
  `content/notes/part-6-neural-architectures/generative-models/diffusion-models/_shared/score-distillation.ts`. Must
  reproduce at the figure defaults (class "top" of the guidance mixture, w = 0, tanh renderer, SGD rate 0.5, 32
  particles, 300 steps, seed 0, t ~ U(0.02, 0.98), w(t) = sigma_t^2) a final rms distance to the class mean near 0.045.
- Checked and still missing: `gaussianMixtureTruth` takes isotropic components only (DY-6 above stands; the DDIM
  samplers figure keeps `_shared/anisotropic-mixture.ts`).

### models-and-decoding-2 (2026-12-11)

Note `speculative-decoding` (expanded) and the `_shared/` modules of
`content/notes/part-6-neural-architectures/large-language-models/models-and-decoding/`.

- **`speculativeExpectedTokens(alpha, gamma)` and `speculativeSpeedUp(alpha, gamma, cost)`** in `omai-engine/nn`,
  beside `speculativeAlgorithm`: the closed forms (1 − α^{γ+1}) / (1 − α) (γ + 1 at α = 1) and that divided by
  γ c + 1, which a run's empirical acceptance rate and tokens per target call are compared with. Users: the
  speculative-decoding figures `DraftAcceptance.tsx` and `SpeculativeDecodingExplorer.tsx`; multi-token-prediction
  quotes the same sum. Stand-in: `models-and-decoding/_shared/speculative-throughput.ts`.
- Swapped, no gap: `totalVariation` (information) for the acceptance rate in DraftAcceptance, `argmaxOf` (base) and
  `entropy` (information, base 2) in `_shared/multi-token-heads.ts`, `generate` (greedy) for `greedyPath` in
  `_shared/beam-example.ts`. Numbers unchanged.
- Still open, unchanged: `passAtK`, `ngramLanguageModel` and `sequenceLogProbs` (models-and-decoding-1).

### autoencoders-1 (2026-12-11)

- **autoencoderRun: encode extra rows at checkpoints** (extends the existing `autoencoderRun` item). A figure that scores a trained VAE needs the codes of rows it did not train on, such as the image of a factor grid. Sketch: an option `probe?: number[][]` whose encoder means each checkpoint returns as `probeCodes`, or, better, a run that returns its trained parameters with `encode(x)` and `decode(z)`. Stand-in: the `probe` option of `content/notes/part-6-neural-architectures/generative-models/autoencoders/_shared/autoencoder-run.ts`. Used by `beta-variational-autoencoder` (BetaVaeExplorer.tsx, through `_shared/beta-vae-study.ts`).

### autoencoders-2 (2026-12-11)

- **Codebook restarts (dead-code revival) for vector quantisation.** `vectorQuantise` and `vqEmaUpdate` cover the VQ-VAE's lookup, losses and moving-average codebook, but nothing revives codes that no latent picks (Dhariwal et al. 2020, Jukebox section 3.1: when a code's mean usage falls below a threshold, reset it to a random encoder output of the current batch). Sketch in `omai-engine/losses`: `restartDeadCodes(codebook [K, D], usage [K], latents [N, D], key, { threshold = 0 }): { codebook: Value, restarted: number[] }`, code j drawing from `foldIn(key, j)`; ideally also an option of `vqEmaUpdate` that resets the counts and sums of the restarted codes, and a running-usage helper (`usage ← decay · usage + (1 − decay) · batch usage`). Stand-in: `restartDeadCodes` in `content/notes/part-6-neural-architectures/generative-models/autoencoders/_shared/codebook-study.ts`. Used by `vector-quantised-variational-autoencoder` (CodebookCollapse.tsx).

### positive-unlabelled-and-partial-labels-1 (2026-12-11)

Notes `complementary-labels`, `partial-label-learning`, `learning-from-similar-and-unlabelled-pairs` (and
`non-negative-positive-unlabelled-learning`, which uses the engine's `puRisk` with no gap). Stand-ins in
`content/notes/part-5-learning-paradigms/weak-supervision/positive-unlabelled-and-partial-labels/_shared/weak-label-risks.ts`;
the training runs that use them are in `_shared/weak-label-training.ts`.

- **`complementaryLabelRisk(logits [n, K], complementary: number[], { correction: 'none' | 'max' })`** in
  `omai-engine/learn`, beside `puRisk`: the unbiased complementary-label risk of Ishida et al. 2019 with the softmax
  cross-entropy, returning `{ risk: Value, perClass: Value [K] }` with
  `perClass_k = mean_i l(k, g(x_i)) − (K − 1)/n Σ_{i: ȳ_i = k} l(k, g(x_i))`; `max` sums `max(0, perClass_k)`. Ideally a
  `complementaryClassifier` estimator with the gradient-ascent rule (Algorithm 1, β and γ). Stand-in:
  `complementaryRisk`. Used by ComplementaryTraining.tsx (unbiased risk below −1000 within 150 steps at the defaults).
- **`complementaryLabels` generator** in `omai-engine/datasets` (or a `complementaryLabels(y, K, key)` helper): one
  label per row uniform over the K − 1 wrong classes, the truth keeping the true labels. Stand-in: `complementaryLabels`.
- **Partial labels: `candidateSets(y, K, q, { mode: 'uniform' | 'paired' }, key)`** (a mask [n, K] that always holds the
  true label; `uniform` adds each wrong label with probability q, `paired` only (y + 1) mod K; ambiguity degree q), and
  the losses **`clplLoss(scores, mask)`** (Cour et al. 2011, logistic ψ), **`prodenLoss(scores, weights)`** with
  **`prodenWeights(proba, mask)`** (Lv et al. 2020), ideally a `partialLabelClassifier({ loss: 'clpl' | 'proden' })`
  estimator on L-BFGS like `labelProportionClassifier`. Stand-ins: `candidateSets`, `clplLoss`, `naivePartialLoss`,
  `prodenLoss`, `prodenWeights`. Used by AmbiguitySweep.tsx (linear softmax, K = 5, 40 points per class: PRODEN 0.92,
  CLPL 0.80, naive 0.73 at q = 0.5 uniform; about 0.5 for all at q = 1 paired).
- **`similarUnlabelledRisk(pairScores, unlabelledScores, prior, { loss })`** (Bao et al. 2018, Theorem 1 in the
  minimum-variance form; needs prior ≠ 1/2) returning `{ risk, similarPart, unlabelledPart }`, and a
  **`similarPairs(y, prior, nPairs, key)`** sampler (class +1 with probability π²/(π² + (1 − π)²), then two distinct
  rows of that class). Stand-ins: `similarUnlabelledRisk`, `similarPairs`. Used by SimilarUnlabelled.tsx (linear
  score by `lbfgs`, L2 0.01; accuracy 0.895 at the true prior 0.7 with 300 pairs and 600 unlabelled points, seed 2).

### training-3 (2026-12-11)

Notes `dropout`, `early-stopping`, `adagrad-and-rmsprop`, `adam` (Part VI feedforward training). Stand-ins in
`content/notes/part-6-neural-architectures/feedforward-networks/training/_shared/`.

- **`earlyStoppingPoint(values: number[], { every = 1, patience = 3, minDelta = 0, mode = 'min' })`** in
  `omai-engine/nn` beside `earlyStopping`: the same rule as the `earlyStopping` and `bestCheckpoint` callbacks applied
  to a recorded metric series (index = epoch), returning `{ best, stop, stopped }`, so a figure can replay one recorded
  run under many patiences without retraining. Stand-in: `stoppingRule` in `early-stopping-run.ts` (checked against the
  callbacks: stop 450 and best epoch 400 at k = 10, P = 5; the callbacks report the same stop and best epoch 399 in
  their zero-based count). Used by early-stopping (ValidationPatience.tsx).
- **`mcDropoutPredictive(model, x, { samples, key })`** in `omai-engine/nn` beside `mcPredictive`: Monte Carlo dropout
  for an ordinary module containing `Dropout` layers (training-mode passes under `foldIn(key, s)`, buffers untouched),
  returning `{ draws: Value [S, …], mean, variance }`. Stand-in: the draws loop in `dropout-run.ts`. Used by dropout
  (DropoutFit.tsx).
- **`sparseFeatureRegression` generator** in `omai-engine/datasets`: binary features with frequencies
  `π_j = min(1, c j^(−a))`, a linear target `w*ᵀx + noise` with `w*` in the truth, and per-feature counts; knobs `n`,
  `features`, `exponent`, `noise`. Stand-in: `sparseStream` in `sparse-features.ts`. Used by adagrad-and-rmsprop
  (SparseFeatures.tsx).

### clustering-3 (2026-12-11)

Notes `k-modes-and-k-prototypes`, `kernel-k-means`, `affinity-propagation`, `birch-and-large-scale-clustering`,
`subspace-clustering-and-co-clustering`, `clustering-in-high-dimensions`, `consensus-clustering` (Part V clustering).
Stand-ins in `content/notes/part-5-learning-paradigms/unsupervised-learning/clustering/_shared/`. Swapped: none (every
existing `_shared` stand-in in the sub-chapter still covers a method the engine lacks).

- **`kPrototypes` estimator** in `omai-engine/cluster` (with `kModes` as the all-categorical case), Huang 1998: rows of
  numeric and integer-coded categorical columns (`categorical: number[]` naming the columns), dissimilarity
  `‖u − ν‖² + γ · mismatches`, prototypes of means and modes (ties to the smallest level, as `stats.mode`), `nInit`
  restarts with `key`, and a traced `kPrototypesAlgorithm` whose state holds `{ phase, prototypes, labels, cost }` per
  half-step. A default γ in the range Huang suggests (a third to two thirds of the mean numeric standard deviation). Stand-in: `kPrototypesTrace`,
  `kPrototypesFit` in `categorical.ts`. Used by PrototypeSteps.tsx and MixedWeight.tsx.
- **`coAssociation(x, { base, k, runs, fraction, key })`** in `omai-engine/cluster` and a **`consensusClustering`**
  estimator (Monti et al. 2003): resampled runs of a base clusterer, the consensus matrix normalised by co-sampling
  counts, the consensus partition by average linkage on 1 − M, and the proportion of ambiguous clustering
  (Şenbabaoğlu et al. 2014) per k. Stand-ins: `coAssociation`, `consensusPartition`, `ambiguity`, `consensusSweep` in
  `consensus.ts`. Used by ConsensusMatrix.tsx (four blobs, two close: ambiguity 0.42, 0.00, 0.19, 0.26, 0.21 at
  k = 2…6 with 100 runs at 80%).
- **`sparseSubspaceClustering` estimator** in `omai-engine/cluster` (Elhamifar and Vidal 2013): per-point lasso over
  the other points with the diagonal excluded (ideally the ADMM form with an affine constraint option), affinity
  |C| + |C|ᵀ, spectral clustering with a precomputed affinity; return labels, C and the affinity. Stand-in:
  `sparseSubspaceClustering` in `subspaces.ts` (one `lassoCoordinateDescent` per point, then
  `spectralClusteringEmbedding` with `affinity: 'precomputed'` and `kMeans`). Used by SparseSubspaces.tsx (three
  lines in 3-D, 90 points: ARI 1.00 at λ = 0.05 against 0.24 for k-means).
- **`spectralClusteringEmbedding` with `affinity: 'precomputed'`** rejects a flat `[n·n]` array with "expected a 2-D
  feature matrix"; accept a `Tensor [n, n]` or flat storage with `n`, and return the embedding as rows `[n, k]`
  rather than a flat `data` array.

### multiclass-1 (2026-12-11)

Notes `multiclass-classification`, `one-versus-rest`, `one-versus-one` (Part V multiclass). Stand-ins in
`content/notes/part-5-learning-paradigms/supervised-learning/classification/multiclass/_shared/reductions.ts`.

- **Bug: `oneVsOne` miscounts votes with a probabilistic base whose `predict` is not a label.** Its `decide` takes the
  hard answer from `predicted(f, x)`, which calls the base's `predict`; a binomial `linearModel`'s `predict` is the mean
  response (a probability in (0, 1)), so `hard === 0` never holds and every pair votes for its second class (on four
  Gaussian blobs every input is predicted class 3, accuracy 0.25). Fix: take the vote from the confidence against the
  threshold the verbs already compute (`conf > threshold ? b : a`), or use the base's `classes`/`predictProba`.
  `outputCode` and `oneVsRest` are unaffected (they use `confidence`). The site avoids the engine's `oneVsOne`
  `predict` until then.
- **`oneVsOne(estimator, { combine: 'votes' | 'dag' | 'coupling', order?, ties?: 'confidence' | 'none' })`**: the
  decision DAG of Platt, Cristianini and Shawe-Taylor (test first against last of the candidate list, drop the loser)
  and the argmax of `pairwiseCoupling` as prediction rules, with `predictProba` by Wu–Lin–Weng coupling of the bases'
  pairwise probabilities when the base has them (libsvm's behaviour), and an optional `pairwiseProbabilities(x)` verb
  returning `[n, K, K]` with r[i][j] = P(i | i or j). Stand-ins: `pairwiseAt`, `votesOf`, `dagWinner`, `ovoDecision`,
  `classifyOvo`. Used by one-versus-one (PairwiseVoting.tsx).
- **`outputCode(estimator, { decoding: 'euclidean' | 'hamming' | 'loss', loss? })`**: Hamming decoding (sign
  disagreements, a zero entry counting one half for ternary codes) and Allwein–Schapire–Singer loss-based decoding
  (sum of the base's margin loss of M_kl f_l) beside the current Euclidean decoding, plus ternary code books
  ({-1, 0, +1}, 0 = class left out of that problem) so one-versus-one and tree codes are output codes too. Stand-in: the
  `ecoc`/`ecoc-loss` branch of `classify`. Used by multiclass-classification and one-versus-rest
  (MulticlassReductions.tsx).
- **`hastieTibshiraniCoupling(r, counts?)`** in `omai-engine/svm` beside `pairwiseCoupling`: the Bradley–Terry fixed
  point p_i ← p_i Σ_j n_ij r_ij / Σ_j n_ij μ_ij (Hastie and Tibshirani 1998). Not used by a figure yet; the
  one-versus-one note's worked example quotes its result (0.358, 0.338, 0.230, 0.075). Also: `pairwiseCoupling` stops
  at libsvm's tolerance 0.005/K, giving (0.345, 0.335, 0.242, 0.079) against the exact solution (0.347, 0.333, 0.242,
  0.078) on that example; an option `{ exact: true }` solving the (K + 1)-dimensional linear system would match the
  paper.

### streaming-and-incremental-learning-1

- **`hoeffdingTreeLearnOne(state, x, y, weight?)`** (or `learnOne` on the fitted model) in `omai-engine/trees`: one
  online update of a Hoeffding tree from a single example with an optional integer or real weight, returning the new
  state, plus `predictOne(state, x)`. Today the algorithm's step reads row `seen % n` of a fixed data set. Stand-in:
  `streamTree` in `_shared/stream-learners.ts` (sets `seen = t` and steps once per copy). Used by
  online-bagging-and-boosting (OnlineEnsembles.tsx) and evaluating-learners-on-data-streams (PrequentialEstimates.tsx).
- **`adwinUpdate(state, value)`** in `omai-engine/learn`: push one value into an ADWIN detector and return
  `{ state, drift: boolean, estimate, width }`, with `adwinInit(delta)`. Today `adwinAlgorithm` steps over a stored
  vector. Stand-in: `onlineAdwin` in `_shared/stream-learners.ts`. Used by online-bagging-and-boosting.
- **`onlineBagging(base, { members, rate = 1, detector?: 'adwin' })`** and **`onlineBoosting(base, { members })`**
  in `omai-engine/ensemble`: Oza–Russell online bagging (Poisson(rate) counts per member and example; rate 6 gives
  leveraging bagging) with optional ADWIN replacement of the worst member, and Oza–Russell online boosting
  (λ ← λ·N/(2λ_sc) or λ·N/(2λ_sw), vote weights log((1 − ε)/ε)). Both as stream learners with `learnOne` /
  `predictOne`. Stand-in: `runEnsembles` in `_shared/online-ensembles.ts` (run in the worker via
  `online-ensembles.stage.ts`). Used by online-bagging-and-boosting. An adaptive random forest would follow.
- **`prequentialError(losses, { fading?: alpha, window?: W })`** in `omai-engine/metrics`: running prequential
  averages, cumulative, sliding-window and fading-factor (S_t = L_t + αS_{t−1}, N_t = 1 + αN_{t−1}, Gama et al. 2013),
  returning the whole curve. Stand-ins: `fadingAverage`, `windowAverage` in `_shared/stream-learners.ts`. Used by
  evaluating-learners-on-data-streams and online-bagging-and-boosting.
- **`kappaTemporal(labels, predictions)`** in `omai-engine/metrics` beside `cohenKappaScore`: κ_per = (p − p_per)/(1 −
  p_per) with p_per the accuracy of the persistent classifier ŷ_t = y_{t−1} (Žliobaitė et al. 2015). Stand-in:
  `kappaTemporal` in `_shared/stream-learners.ts`. Used by evaluating-learners-on-data-streams.

### weak-supervision-1 (2026-12-11)

- **`confidenceLoss`** (`omai-engine/losses`, beside `selfDistillationLoss`): the auxiliary confidence loss of Burns et
  al. (2023, weak-to-strong generalisation), `confidenceLoss(logits: Value, weakTargets: TensorLike, { alpha: number,
threshold?: 'median' | 'share' | number }) => Value`: the mean of `CE(p, (1 - alpha) * weak + alpha * harden(p, t))`
  with `p` the student's probabilities, `harden` the indicator `p > t` treated as a constant (no gradient), and `t` the
  batch median (`'median'`, the paper's rule), the quantile matching the weak targets' class share (`'share'`), or a
  fixed number; multiclass: harden to the arg max. Returns a differentiable scalar for `fit`/`mlpClassifier` objectives.
  Optionally a `warmup` helper for alpha (linear from 0 to alpha_max over a fraction of the steps). Site stand-in:
  `content/notes/part-5-learning-paradigms/weak-supervision/_shared/weak-to-strong.ts` `confidenceFit` (alternating
  weighted refits of a `linearModel` binomial head on duplicated rows, the self-bootstrapping form of the loss). Used by
  weak-to-strong-generalisation.

### crowdsourcing-1 (2026-12-11)

- **`dawidSkene` mode `'mace'`** (`omai-engine/learn`): MACE (Hovy et al. 2013), the response matrix
  `P(vote l | true j) = theta_k [l = j] + (1 - theta_k) xi_kl` with trustworthiness `theta_k` and spam distribution
  `xi_k`, uniform class prior; EM with the expected copy indicator
  `c_ik = T_i[l_ik] theta_k / (theta_k + (1 - theta_k) xi_k[l_ik])`, then `theta_k = mean c_ik`,
  `xi_kl ∝ sum over votes l of (1 - c_ik)`, with `smoothing` as Beta/Dirichlet pseudo-counts (MAP; optionally the
  paper's variational Bayes with Beta(0.5, 0.5) and Dirichlet(10) priors). Fitted verbs as the other modes plus
  `trust: number[]` and `strategy: number[][]`. Site stand-in: `mace` in
  `content/notes/part-5-learning-paradigms/weak-supervision/crowdsourcing/_shared/crowd.ts`. Used by
  label-aggregation-methods.
- **`crowdClassifier(base?, { maxIter, smoothing, mode: 'two-coin' | 'full' })`** (`omai-engine/learn`): learning
  from crowds (Raykar et al. 2010) as an estimator fitted on `{ x, votes }` (votes `[items, annotators]`, -1 abstains):
  EM in which the E-step combines the classifier's log-odds with each annotator's log-likelihood ratio and the M-step
  refits the annotators (sensitivity/specificity or confusion matrices, with pseudo-counts) and the base classifier on
  the soft targets (any estimator accepting sample weights; default binomial `linearModel`). Returns the classifier's
  verbs plus `posterior`, `sensitivity`, `specificity` (or `confusions`). Site stand-in: `crowdClassifier` in
  `content/notes/part-5-learning-paradigms/weak-supervision/crowdsourcing/_shared/raykar.ts` (two-coin, logistic
  regression via weighted duplicated rows). Used by learning-from-crowds.
- **`crowdLabels` truth**: `truth.extra.posterior` and `confusion` are typed `unknown`; a typed accessor (or a
  `votesMatrix(data)` helper turning the interactions into the `[items, workers]` votes matrix with -1) would save
  every caller the same conversion (`drawCrowd` in `_shared/crowd.ts`).

### clustering-4

- **Self-tuning affinity** in `omai-engine/cluster`: `affinityMatrix(x, 'self_tuning', { nNeighbors = 7 })` returning the
  flat `[n, n]` matrix W_ij = exp(−d²(x_i, x_j) / (σ_i σ_j)), zero diagonal, with σ_i the distance from x_i to its
  K-th nearest other point (Zelnik-Manor and Perona 2004); also accepted as `affinity: 'self_tuning'` by
  `spectralClustering` and `spectralClusteringEmbedding`, and a `localScales(x, nNeighbors)` helper returning the σ_i.
  Stand-in: `selfTuningAffinity`, `localScales` in
  `content/notes/part-5-learning-paradigms/unsupervised-learning/clustering/_shared/spectral-affinities.ts` (`cdist`
  plus `kNearest`, clustered through `spectralClusteringEmbedding(…, { affinity: 'precomputed' })` and `kMeans`).
  Used by spectral-clustering (SelfTuningAffinity.tsx).
- **`spectralClustering` hyperparameter space:** `gamma` is limited to [1e-3, 100], so a Gaussian lengthscale below
  0.071 cannot be fitted through the estimator, and `affinity` excludes `'precomputed'`. Widen `gamma` (for example
  to [1e-4, 1e4], log) and accept `'precomputed'` (and the self-tuning affinity above). Until then
  `spectralFit` in the same `_shared/spectral-affinities.ts` runs `spectralClusteringEmbedding` and `kMeans` itself.
  Used by spectral-clustering (SpectralExplorer.tsx).
- **Indexed DBSCAN:** `dbscan.with({ eps, minSamples, algorithm: 'auto' | 'kd_tree' | 'ball_tree' | 'brute', leafSize })`
  answering its range queries through `kdTree` / `ballTree` `queryRadius` (today the fit time grows as n²: about
  0.7 s at n = 4000 in two dimensions, where a KD tree makes about 34 distance evaluations per query), and reporting the
  distance evaluations in its explanation. The DBSCAN note's RangeQueryCost figure measures the queries directly with
  `kdTree` (`_shared/range-query-cost.ts`), so it needs no stand-in.

### foundations-3 (2026-12-11)

- **`plsa` estimator (probabilistic latent semantic analysis, the aspect model)** in `omai-engine/decomposition`, beside
  `nmf` and `latentDirichletAllocation`. Hofmann's EM on a count matrix `[D, V]`:
  `plsa.with({ nComponents, maxIter, tol, temperature = 1, init: 'random' | 'nndsvda' | 'custom', topicsInit, mixturesInit }).fit({ x })`
  with `params = { topics: number[][] /* [K, V], rows P(w | z) */, mixtures: number[][] /* [D, K], rows P(z | d) */, logLikelihood: number }`
  and verbs `transform(x)` (folding in: EM on the mixtures of new rows with the topics fixed), `score({ x })` (mean
  log-likelihood per word). Also `plsaAlgorithm(x, init, { temperature })` as a traced `Algorithm`, one EM iteration
  per step (the tempered E-step `P(z | d, w) ∝ [P(z | d) P(w | z)]^temperature`), observing the log-likelihood, so a
  figure can scrub the iterations and a held-out score can be computed per step. Stand-in:
  `content/notes/part-5-learning-paradigms/unsupervised-learning/topic-models/foundations/_shared/plsa.ts`
  (`plsaEmStep`, `plsaTrace`, `logLikelihoodPerWord`). Used by `probabilistic-latent-semantic-analysis` (PlsaEm).
  The figure compares it with `nmfAlgorithm` (KL, multiplicative): the two share fixed points but not iterates.

### time-series-anomalies-1 (2026-12-11)

- **`forecastResidualDetector` (one-step forecast-residual anomaly monitor)** in `omai-engine/timeseries` (or
  `anomaly`): `forecastResidualDetector(y, forecaster, { start, threshold, scale, protect })` where `forecaster` is a
  fitted model with a one-step filter (`EtsFit`, an ARIMA fit, a state-space model; for a Kalman model the innovation
  variance gives the scale per step), `scale` is `'model'` (the fit's sigma, or the innovation variance per step),
  `'mad'` (1.4826 times the MAD of the last `window` residuals) or a number, and `protect` replaces each flagged value
  by its forecast before the state update (optionally `maxConsecutive` to stop protecting after a run, so a level shift
  is absorbed). Returns `{ forecast, z, flagged }` per step (NaN before `start`), ideally as a traced `Algorithm` one
  observation per step so a figure can scrub it. Stand-in: `forecastResidualDetector` in
  `content/notes/part-5-learning-paradigms/anomaly-detection/time-series-anomalies/_shared/series-anomalies.ts`
  (reruns `etsFilter` after each replaced value, O(flags · n)). Used by `forecast-residual-anomaly-detection`
  (ResidualMonitor).

### feedforward-networks-1 (2026-12-11)

Swapped to the engine in `part-6-neural-architectures/feedforward-networks/`: RBM training, Gibbs sampling, exact
log-likelihood and the bars-and-stripes data (`contrastiveDivergenceAlgorithm`, `rbmGibbs`, `rbmLogLikelihood`,
`sampleBinary`, `barsAndStripes`); Hebb weights and Hopfield energy (`hopfieldWeights`, `hopfieldEnergy`); the
modern Hopfield update (`modernHopfieldUpdate`); Onsager's magnetisation (`onsagerMagnetisation`,
`pottsCriticalCoupling`); KL divergence (`klDivergence`); Monte Carlo dropout (`mcDropoutPredict`). Still composed
in the site:

- **Unrectified polynomial interaction for `denseAssociativeMemory`.** `denseAssociativeMemory(patterns, {
interaction: 'polynomial', degree, rectified: false })` with `F(x) = x^n` on the raw overlap `x = xi . s` (no
  `(m_+)`), so that degree 2 is exactly the classical Hebb network (mirror states included) and odd degrees penalise
  anti-aligned patterns. Stand-in: `denseRecall` in
  `energy-based-networks/modern-hopfield-network/dense.ts` (incremental overlaps, O(NK) per sweep). Used by
  `modern-hopfield-network` (ModernHopfield, CapacityCurves).
- **Temperature and a per-update record in `hopfieldRecallAlgorithm`.** `HopfieldRecallOptions.temperature`
  (Glauber: `s_i = +1` with probability `1 / (1 + exp(-2 h_i / T))`; T = 0 is today's rule) and, on the tape, the
  visited unit and whether it flipped at each update, so a figure can scrub a run without storing states. Stand-in:
  `runAsync`, `stateAt` in `energy-based-networks/_shared/spins.ts`. Used by `hopfield-network` (HopfieldMemory)
  and `energy-based-networks` (EnergyLandscape).
- **Single-spin Ising updates with a field and the Glauber rule.** The cluster-update module has a Metropolis sweep in
  the Potts convention only. Sketch: `isingSpinUpdate(lattice, { temperature, field, rule: 'metropolis' | 'glauber' },
u) -> { site, deltaE, probability, flipped }` on ±1 spins with J = 1, plus `isingEnergyPerSite(lattice, field)`.
  Stand-in: `updateSpin`, `sweepLattice`, `latticeEnergy` in `energy-based-networks/_shared/spins.ts`. Used by
  `ising-model` (IsingLattice).
- **A small fully connected Boltzmann machine.** `boltzmannMachine(visible, hidden)` with exact joint and visible
  marginal by enumeration (at most about 16 units), sequential Gibbs sweeps, and an exact or persistent-chain learning
  `Algorithm` (positive phase from the exact hidden posterior) with KL(data ‖ model) on the tape. Stand-in:
  `energy-based-networks/boltzmann-machine/bm.ts`. Used by `boltzmann-machine` (BoltzmannLearning).

### linear-2 (2026-12-11)

Swapped to the engine in `part-5-learning-paradigms/supervised-learning/regression/linear/`: the SGD runs of
`stochastic-gradient-descent-for-linear-models` (`sgdStudy` in `_shared/diabetes.ts`) now take their updates from
`sgd` (ridge, with `weightDecay`), `sgdCumulativeL1` (lasso), `chain(addDecayedWeights, sgdCumulativeL1)` (elastic
net), `multiTransform` (unpenalised intercept) and `incrementalUpdate` (iterate averaging). The hand-written
cumulative-penalty loop is gone; the weights agree with it to 1e-13. Still composed in the site:

- **Penalised SGD regressor.** Already sketched above (`linearSgdAlgorithm`, `sgdRegressor`); the per-row loop,
  epoch shuffling and per-epoch recording remain in `sgdRun` in `_shared/diabetes.ts`. With the estimator, an
  `average` option (running mean of iterates, scikit-learn's `average=True`) is also wanted. Used by
  `stochastic-gradient-descent-for-linear-models` (SgdTrajectories).
- **Inverse-power learning-rate schedule.** scikit-learn's `invscaling`, `eta_t = eta0 / (t + 1)^power` with any
  power (default 0.25). Sketch: `inversePowerDecay(init: number, power: number): LearningRateSchedule`;
  `inverseSqrtDecay` is the case power = 0.5. Stand-in: the closure `(step) => ETA0 / (step + 1) ** POWER_T` in
  `sgdRun`. Used by `stochastic-gradient-descent-for-linear-models`.

### ordinal-regression-1 (2026-12-11)

Swapped to the engine in `part-5-learning-paradigms/supervised-learning/ordinal-regression/`: the cumulative logit,
cumulative probit and continuation-ratio models of the shared ordinal lab (`_shared/ordinal.ts`) are now fitted by
`ordinal({ link, mode, alpha })` and evaluated with `ordinalProbabilities` (held-out accuracy and MAE agree with the
old Adam fits to 0.004); the hand softmax is `softmaxRows`. Still composed in the site:

- **Adjacent-category mode of `ordinal`.** `OrdinalMode` has `cumulative` and `sequential` only. Sketch: `mode:
'adjacent'` in `ordinal`, `ordinalLogLikelihood`, `ordinalProbabilities` and `ordinalSmoothProblem`, with
  `log P(Y = k + 1 | x) / P(Y = k | x) = x beta - theta_k`, i.e. class scores `a_k = k (x beta) - sum_{j<k} theta_j`
  under a softmax; thresholds free (no order), Newton by default, Wald table as for the other modes. A
  `direction: 'forward' | 'backward'` option for `sequential` (stop given `Y >= k` or given `Y <= k`) and the
  stereotype model (`log P(Y = k)/P(Y = 1) = alpha_k - phi_k x beta`, learnt `0 = phi_1 <= ... <= phi_K = 1`) would
  complete the family. Stand-in: `fitAdjacentCategory`, `adjacentCategoryProbabilities` in
  `ordinal-regression/_shared/adjacentCategory.ts` (engine `lbfgs` on an autodiff likelihood). Used by
  `continuation-ratio-and-adjacent-category-models` (LinkFamilies, FamilyEffects) and every note with the shared
  ordinal lab (`adjacent-category` model).

### learning-from-label-proportions-1 (2026-12-11)

Swapped to the engine in `part-5-learning-paradigms/weak-supervision/learning-from-label-proportions/`: the three
logistic fits of `_shared/llp.ts` (ProportionLoss) are now `labelProportionClassifier` (proportion loss) and
`linearModel({ family: 'binomial' })` on soft and on true labels; the hand gradient descent is gone. The new figure of
`mean-map-and-invcal` draws its bags from `labelProportionBags`. Still composed in the site:

- **`meanMapClassifier` in `omai-engine/learn`**, beside `labelProportionClassifier` and on the same `bagData` with
  `proportions`: the mean map of Quadrianto et al. 2009. Sketch: `meanOperator(x, bags, proportions): { classMeans:
number[][] /* [c][d + 1] by least squares on the bag means, B = Pi M */, operator: number[], prior: number[] }` and an
  estimator `meanMapClassifier({ l2, maxIter, laplacian?: { gamma, graph: 'proportion' | 'feature' } })` whose fit
  minimises `mean_i g(theta | x_i) - mu_XY . theta + l2 |w|^2` (softmax-linear, L-BFGS), with `laplacian` giving the
  Laplacian mean map of Patrini et al. 2014 (bag-and-class means from `(Pi-system) + gamma tr(X' L X)` in closed form)
  and an `alternating: true` option for AMM. Report `classMeans`, `operator` and whether the fit hit the iteration cap
  (an estimate outside the hull of achievable operators diverges without `l2`). Stand-in: `meanMap` in
  `learning-from-label-proportions/_shared/mean-map.ts` (engine `lstsq` + `lbfgs`, binary only). Used by
  MeanMapExplorer.tsx (defaults: random bags of 10, accuracy 0.925, log loss 0.257; sorted bags 0.880 and 0.299).
- **Per-sample tube width in `linearSvr` and `svr`**: `epsilon: number | readonly number[]` (one half-width per row),
  ideally with `sampleWeight` too. Inverse calibration (Rüping 2010) needs it: one super-instance per bag with tube
  `epsilon / (pi_k (1 - pi_k))`. Optionally an `invCal({ C, epsilon, clip, kernel })` estimator on `bagData` that
  builds the bag-mean (or mean-kernel) super-instances itself. Stand-in: `invCal` in `_shared/mean-map.ts` (squared
  tube loss by `lbfgs`). Used by MeanMapExplorer.tsx.

### dimensionality-reduction-2 (2026-12-12)

Newly used in `part-5-learning-paradigms/unsupervised-learning/dimensionality-reduction/`: `rotateLoadings`,
`latentVerbs`, `lstsq`, `standardScaler` and `mtcarsRegression` (factor-analysis, VarimaxRotation.tsx through
`_shared/factor-rotation.ts`). No stand-in was swapped: `latentFactors` in `_shared/synthetic.ts` still waits for DS-14
(`factorCovarianceData` with block loadings and geometric uniquenesses).

- [ ] **Rotation criterion and rotation matrix from `rotateLoadings`.** It returns only the rotated loadings, so a figure
      that draws the rotated axes or the criterion against the angle has to recover the rotation by least squares and
      re-implement the criterion. Sketch: `rotationCriterion(loadings: number[][], method: 'varimax' | 'quartimax' |
'oblimin', { normalise?: boolean, gamma?: number }): number` (raw varimax: sum over factors of the variance of the
      squared loadings), and `rotateLoadings(..., { returnDetails: true })` giving `{ loadings, rotation: number[][] /* [q, q]
orthogonal, loadings = input · rotation */, criterion: number, iterations: number }`, plus `normalise` (Kaiser row
      normalisation by the communalities, on by default in R's `varimax`). Stand-in: `varimaxCriterion` and the `lstsq`
      angle recovery in `dimensionality-reduction/_shared/factor-rotation.ts`. Used by `factor-analysis` (VarimaxRotation).
- [ ] **`rotateLoadings` stalls at stationary points.** It starts from the identity, so loadings that sit exactly at a
      stationary point of the criterion come back unchanged: a perfect two-block structure turned by exactly 45° (rows
      (0.566, −0.566), …, V = 0.0065, the minimum) is returned as is, while the same structure turned by 30° is rotated back
      to V = 0.136. Sketch: `{ starts?: number, key?: Key }` for random orthogonal starts (keep the best), as GPArotation's
      random starts do.
- [ ] **Oblique rotations.** Promax (Hendrickson and White 1964) and oblimin/geomin, with factor correlations. Sketch:
      `obliqueRotation(loadings, method: 'promax' | 'oblimin' | 'geomin', { power?: number /* promax, 4 */, gamma?: number
/* oblimin, 0 = quartimin */ }): { pattern: number[][], structure: number[][], factorCorrelation: number[][] }`, and
      `rotation: 'promax' | 'oblimin'` in `factorAnalysis`. Used by `factor-analysis` (described in the text; no figure yet).

### neural-topic-models-1 (2026-12-12)

Nothing in `part-5-learning-paradigms/unsupervised-learning/topic-models/neural-topic-models/` duplicated an engine
export (its `_shared/` held only diagram specs). The new figure of `topic-modelling-with-large-language-models`
(PromptTopicRuns) uses `makeBlobs`, `pairwiseSimilarities`, `linkageMatrix` + `cutTree`, `hdbscan`,
`normalizedMutualInfoScore`, `purity`, `choice` and `permutation`. Still composed in the site:

- **`leaderClustering` in `omai-engine/cluster`**: the single-pass leader algorithm (Hartigan 1975; also called
  sequential or threshold clustering, BSAS). Sketch: `leaderClustering(x, threshold, { metric: 'cosine' |
'euclidean' | ..., kind: 'similarity' | 'distance', order?: readonly number[], update?: 'fixed' | 'mean' })` returning
  `{ leaders: number[] /* row of each leader */, centres: number[][], counts: number[], labels: number[] }`: rows are
  read in `order` (default 0..n-1); a row farther than `threshold` from every centre (or less similar) starts a new
  cluster, otherwise it joins the nearest; `update: 'mean'` moves the centre to the running mean (online k-means
  without a fixed k). An `Algorithm` form that steps one row at a time would let figures animate the order
  dependence. Stand-in: `leaderClustering` in `neural-topic-models/_shared/llmTopics.ts` (fixed leaders, cosine).
  Used by PromptTopicRuns.tsx (a simulation of TopicGPT's generate, merge and assign stages).

### isolation-and-ensembles-1 (2026-12-12)

Swapped in `part-5-learning-paradigms/anomaly-detection/isolation-and-ensembles/isolation-forest/`: `iforest.ts` now
fits the engine estimator `isolationForest({ nEstimators, maxSamples, extended })` and scores with `scoreSamples`
(the hand-built loop of subsamples, `isolationTree` calls and averaged `2^(-h/c)` scores is gone); its data come from
`makeBlobs`. The new ExtendedIsolationFigure uses the same estimator with `extended: true`. No stand-in was needed.

- [ ] **Extended isolation trees stop at a split that leaves one side empty.** `isolationTree(..., { extended: true })`
      returns a leaf (size m, path depth + c(m)) when the random hyperplane puts every row on one side. Hariri's reference
      code (github.com/sahandha/eif, `eif_old.py` and `eif.cxx`) keeps such a split: the empty side is an external node
      of size 0, and a point that falls there ends its path at that depth with no c() term. Splits that miss the data are
      common (the intercept is uniform in the bounding box, whose corners are often empty), and they are what isolates far
      points early. Measured on one N(0, I) blob of 500 points, t = 100, ψ = 256, mean of 10 forests: score at (4, 0) 0.64
      (engine) against 0.69 (reference rule); at the origin 0.43 against 0.39. The engine's extended map has visibly less
      contrast than the standard one. Sketch: in the extended branch, recurse into both children even when one is empty
      (an empty child is `{ leaf: true, size: 0 }`, and `pathLength` adds `averagePathLength(0) = 0`); only a node whose
      rows are all identical stays a leaf. Used by `isolation-forest` (ExtendedIsolationFigure, whose text describes the
      reference rule).
- [ ] **Extension level of the extended isolation forest.** Sketch: `isolationForest({ extended: true, extensionLevel?:
number })` with `extensionLevel` in 0..d−1 (default d−1): at each split, set d − ℓ − 1 randomly chosen components
      of the normal to zero (Hariri et al. 2021, section "High Dimensional Data and Extension Levels"); ℓ = 0 is the
      standard forest with uniform-in-box thresholds. Used by `isolation-forest` (described in the text; no figure yet).

### manifold-learning-2 (2026-12-12)

Swapped in `part-5-learning-paradigms/unsupervised-learning/manifold-learning/`: `evaluating-embeddings/CoRanking.tsx`
no longer uses the hand-written roll, blobs, PCA, Isomap, Laplacian eigenmaps, t-SNE, UMAP, ranks and co-ranking of
`unsupervised-learning/_shared/manifold.ts` (that module stays for the dimensionality-reduction figures). It now runs
`swissRollEmbedding`, `makeBlobs`, `pca`, `isomap`, `spectralEmbedding`, `tsne`, `umap` and `coRankingMatrix` in a
stage worker. The new MethodMap of `manifold-learning` adds `locallyLinearEmbedding`, `pacmap`, `swissRoll`, `pdist`
and `spearman`. Still composed in the site:

- [ ] **Rank measures from a co-ranking matrix, at many K.** `trustworthiness(x, embedded, k)` and `continuity` rank
      both point sets on every call, so a curve over K = 1..80 costs 160 rankings of n points. Sketch:
      `coRankingQuality(q: number[][], k: number) => { trustworthiness, continuity, qNx, bNx? }` on the matrix of
      `coRankingMatrix` (intrusions: data rank > K and embedded rank <= K, weighted by data rank - K; extrusions the
      transpose; Q_NX the upper-left K x K block over nK), or `coRankingCurves(q, kMax)` returning the arrays, next to
      `rnxCurve`. Stand-in: `rankQuality` in `manifold-learning/_shared/embeddings.ts`. Used by CoRanking
      (evaluating-embeddings) and MethodMap (manifold-learning).

### transfer-and-meta-learning-1 (2026-12-12)

- [ ] **Penalty centre in linearModel (L2-SP, a Gaussian prior with non-zero mean).** `linearModel` penalises
      `alpha · |beta|^2 / 2` about zero; parameter transfer pulls the weights towards a source fit instead. Sketch:
      `linearModel({ family, alpha, centre?: { coef: ArrayLike<number>; intercept?: number }, penaliseIntercept?: boolean })`
      penalising `alpha / 2 · |beta − centre.coef|^2` (and the intercept about `centre.intercept` when asked), per-sample
      scaled as now, so that `alpha = lambda / n` is a prior worth `lambda` examples. Equivalent through an offset
      `x · centre` (the "Offset in GLM fits" entry above) for an unpenalised-intercept fit. Stand-in: `fitTowards`
      (binaryCrossEntropyWithLogits + engine `lbfgs`) in
      `content/notes/part-5-learning-paradigms/transfer-and-meta-learning/_shared/transfer-curves.ts`. Used by
      transfer-learning/SourceUses.tsx; hierarchical-bayesian-transfer and multi-task soft sharing would use it too.

### reconstruction-methods-1 (2026-12-12)

`principal-component-reconstruction-error` (SubspaceSplit, MonitoringCharts) uses the engine's `pca` (fitted with
every component, then cut to k with `pcaVerbs`), `standardScaler`, `multivariateNormal`, `chi2`, `fDistribution`,
`normal`, `covarianceEllipse` and `squaredMahalanobis`. Nothing in the sub-chapter duplicated an engine export
before this batch. Still composed in the site, in `reconstruction-methods/_shared/pca-monitoring.ts`:

- [ ] **PCA monitoring statistics and control limits** (the detector half is evaluation-1's `pcaDetector` sketch; this
      adds what process monitoring needs). Sketch, in `omai-engine/anomaly`:

  ```ts
  pcaMonitor(fit: FittedPca | PcaParams, k?: number): {
    score(x): { t2: number[]; q: number[]; scores: number[][]; residuals: number[][]; contributions: number[][] }
    t2Limit(alpha, { method: 'chi2' | 'f' }): number   // F: k(n-1)(n+1)/(n(n-k)) F_{k,n-k} (Tracy, Young, Mason 1992)
    qLimit(alpha, { method: 'box' | 'jackson-mudholkar' }): number   // from the discarded eigenvalues
    combinedIndex(x, alpha): { phi: number[]; limit: number }        // Yue and Qin 2001, Box's g chi2_h limit
    reconstructionContributions?(x): number[][]                      // Alcala and Qin 2009
  }
  ```

  `pca` with `nComponents: k < p` keeps only the mean of the discarded eigenvalues (`noiseVariance`), so the Q limits
  (which need θ₁, θ₂, θ₃ of the discarded eigenvalues) force a fit with every component. Sketch: `discardedVariance:
number[]` in `PcaParams`. Stand-ins: `pcaMonitor`, `t2Limit`, `qLimit`, `thetas`.

### unsupervised-learning-1

Batch on the unsupervised-learning overview and the root `unsupervised-learning/_shared/` modules (2026-12-12). The
hand-written eigensolver (`eigen.ts`, `linalg.ts`), t-SNE (`tsne.ts`), toy-data generators and the PCA, classical MDS,
kernel PCA, Isomap, Laplacian eigenmaps, UMAP and trustworthiness code in `manifold.ts` were replaced by `pca`,
`classicalMds`, `kernelPca`, `isomap`, `spectralEmbedding`, `tsne`, `umap`, `trustworthiness`, `continuity`,
`swissRoll`, `sCurve`, `moons`, `circles` and `makeBlobs`. Still composed in the site:

- [ ] **Neighbour-truncated kernel in `diffusionMap`.** `diffusionMap` keeps the dense Gaussian kernel. On a Swiss roll
      of 240 points a kernel wide enough to connect the sheet leaks between its layers: with ε the squared mean distance to
      the 6th neighbour, the dense map's first coordinate has Spearman correlation 0.29 with the position along the roll,
      against 1.00 when the kernel is cut to the symmetrised 6-nearest-neighbour graph. Sketch: `diffusionMap({ nNeighbors?:
number | null /* null: dense, as now */, epsilon, alpha, time })`, zeroing the kernel off the symmetrised k-NN graph
      (self-loops kept) before the α-normalisation. Used by `dimensionality-reduction/MethodExplorer.tsx` (through
      `method-explorer.stage.ts`). Stand-in: `neighbourDiffusionMap` in
      `content/notes/part-5-learning-paradigms/unsupervised-learning/_shared/manifold.ts` (engine `eigh` on
      D^(-1/2) K D^(-1/2)).
- [ ] **Exact t-SNE speed.** `tsne.with({ perplexity: 30, maxIter: 500, method: 'exact' })` on 240 points in three
      dimensions takes about 1.6 s in Node, against about 0.5 s for the site's former hand-written exact t-SNE (400 steps on
      number[][] rows), and Barnes-Hut is no faster at this size. The method explorer now runs it in the stage worker; a
      figure that runs t-SNE on a drag cannot. Sketch: a Float64Array fast path for the exact gradient (no per-step tensor
      allocation) when nothing is traced.

### differential-equations-1 (2026-12-12)

- [ ] **`compareGradientMethods` reports a failed method instead of throwing.** On the Van der Pol oscillator with
      μ = 2.5, T = 6 and rtol 1e-6 (loss x(T), x(0) = (2, 0)) the backsolve adjoint's backward solve fails ("dop853:
      required step size is less than spacing between numbers") and the whole comparison throws, so the four methods that
      work are lost too. Sketch: `GradientEstimate` gains `failed?: string` (gradients NaN, nfev and stored as far as the
      method got) and the comparison goes on. Used by
      `neural-ordinary-differential-equations/AdjointGradients.tsx` (through `adjoint.stage.ts`), which on a throw runs
      each method alone (`forwardSensitivities`, `odeintAdjoint` with each `adjoint` variant, `grad` through `solveIvp`)
      and shows no evaluation or storage counts.
- [ ] **Stability region of a linear multistep method.** `stabilityRegion` covers Runge-Kutta methods and
      `boundaryLocus` draws the boundary of a multistep method's region, but nothing samples a multistep method's
      amplification, the largest root modulus of ρ(ζ) − zσ(ζ), over a grid of z. Sketch:
      `multistepStabilityRegion(alpha, beta, { re, im, n }): SampledStabilityRegion` in `dynamics/ode`, NaN where the
      leading coefficient vanishes, plus the BDF coefficients of orders 1 to 6 as constants beside `RK4`. Used by
      `numerical-ode-solvers/StabilityRegion.tsx`. Stand-in: `bdfAmplification` and `bdfRegion` in
      `content/notes/part-1-mathematical-foundations/mathematics/differential-equations/_shared/multistep-stability.ts`
      (engine `polyroots` on |p|² for the complex-coefficient characteristic polynomial).

### inference-1

- **`structuredUnitMasks(params, sparsity, options?)`** (`omai-engine/nn`, beside `structuredMask`): dependency-aware
  structured pruning of a chain of layers. `structuredMask` zeroes slices of one tensor; removing a hidden unit also
  removes its bias and the matching input column of the next layer, and the output layer's units must never be removed.
  Signature: `structuredUnitMasks(params: Params, sparsity: number, { target?: 'units' | 'weights', norm?: 1 | 2,
layers?: string[] }) => { masks: Masks; unitsRemoved: Record<string, number>; weightSparsity: number }`. With
  `target: 'weights'` it picks the unit count whose resulting weight sparsity (dead outgoing columns included) is closest
  to `sparsity`. Torch analogue: torch-pruning's dependency graph. Stand-in: `pruneMasks(..., 'structured')` and
  `structuredUnits` in `content/notes/part-8-practice/engineering/inference/_shared/pruning-study.ts`. Used by
  pruning-and-sparsity (PruningPatterns).

### augmentation-principles-1 (2026-12-12)

Stand-in in `content/notes/part-3-data/data-centric-learning/augmentation-and-synthetic-data/augmentation-principles/_shared/augmentation-families.ts` (`augmentPoints`).

- [ ] **Augmentation modifiers for tabular and point data** (`omai-engine/data`, beside `withRandomCrop` and
      `withRandomFlip`, which act on images only). Sketch: `withJitter(input, { sd: number, columns?: number[], key })`
      (Gaussian noise added to the chosen feature columns; DS-12's `inputJitter` is the same idea with copies);
      `withRandomRotation(input, { maxAngle: number /* radians */, plane?: [number, number], centre?: number[], key })`
      (each row rotated about `centre` in the plane of two columns by an angle uniform in [-maxAngle, maxAngle]);
      `withRandomScaling(input, { range: [number, number], centre?: number[], key })` (each row scaled from `centre` by
      a factor uniform in `range`). Each keeps the labels, records the drawn noise, angles or factors in
      `truth.latents`, and accepts a `Value` batch inside a `fit` objective (fresh draws per step from `scope.key`).
      Used by `augmentation-principles` (AugmentationFamilies.tsx, through `augmentation-families.stage.ts`), which
      measures each copy's label change against the generator's `truth.posterior`.

### image-augmentation-1 (2026-12-12)

Stand-ins in `content/notes/part-3-data/data-by-modality/image-data/image-augmentation/_shared/augment.ts` (the
gallery of the `image-augmentation` note, `AugmentationGallery.tsx`) and `_shared/rotation-study.ts`
(`RotationAugmentation.tsx`, through `rotation-study.stage.ts`). Flips, padded crops and cutout already use the engine's
`withRandomFlip`, `withRandomCrop` and `withCutout`.

- [ ] **Random affine and rotation modifiers.** `withRandomAffine(input, { degrees?: number | [lo, hi], translate?:
[fx, fy], scale?: [lo, hi], shear?: [lo, hi], fill?, key })` and `withRandomRotation(input, { degrees, fill?, key })`
      in `omai-engine/data` beside `withRandomCrop` (torchvision RandomAffine / RandomRotation): bilinear pixels, nearest
      masks, each box replaced by the upright box around its mapped corners and dropped when it loses its area, the drawn
      matrix per image in `truth.latents`. Stand-in: `warp` and `rotation` in `augment.ts` (engine
      `image.affineTransform` per image), and `rotateRows` in `rotation-study.ts` (engine `image.rotate` per image, about
      60 µs for one 16 by 16 image, so turning 100 images at each of 150 steps costs about 1 s of a 2 s training figure; a
      batched path would help).
- [ ] **RandAugment and TrivialAugment.** `withRandAugment(input, { n, magnitude, scale?: 10 | 30, key })` and
      `withTrivialAugment(input, { key })`: the 14 operations of Cubuk et al. (identity, autocontrast, equalise, rotate,
      solarise, colour, posterise, contrast, brightness, sharpness, shear x/y, translate x/y), AutoAugment's ranges at
      M = 10 (30°, shear 0.3, translation 150/331 of the side, enhancement factors 1 ± 0.9, 4 bits), a random sign for the
      signed ones, geometric ones moving boxes and masks; `truth.latents` names the operations and signs drawn. Stand-in:
      `randAugment` in `augment.ts` (on engine `affineTransform`, `rgbToGrey`, `equalizeHist`, `gaussianFilter`).
- [ ] **Resized crop and colour jitter that move annotations.** The `withRandomResizedCrop` and `withColourJitter`
      sketched under self-supervision-1 are also used here; `withRandomResizedCrop` should map and clip boxes and resample
      masks by nearest neighbour as `withRandomCrop` does. Stand-ins: `resizedCrop` (torchvision's ten-attempt rule, then
      the whole image) and `colourJitter` in `augment.ts`.

### graph-data-1 (2026-12-12)

- **`addRandomEdge(key, edgeIndex, numNodes, p, { undirected? })`** in `omai-engine/nn` (beside `dropEdge`; PyTorch Geometric's `add_random_edge`): add `round(p · E)` edges between distinct nodes not yet joined, drawn uniformly; returns `{ edgeIndex, added }` (all edges and the new ones, `[2, E']`). Used by graph-augmentation (stand-in `addRandomEdges` in `content/notes/part-3-data/data-by-modality/graph-data/_shared/augmentation.ts`).
- **`maskFeature(key, x, p, { mode: 'node' | 'column' | 'entry', fill? })`** in `omai-engine/nn` (PyTorch Geometric's `mask_feature`; GraphMAE node masking, GRACE and GCA column masking): replace whole rows, whole columns or single entries by `fill` (default 0) with probability `p`; returns `{ x, mask }`. Used by graph-augmentation (inline stand-in in `augmentView`, same file).

### differential-equations-2 (2026-12-12)

- **`continuityEquation(velocity, p0, domain, cells, { dt, tEnd, every?, scheme?: 'upwind' | 'muscl' })`** in `omai-engine/dynamics/pde` (beside `conservationLaw`): the linear continuity equation p_t + (v(x, t) p)_x = 0 by finite volumes with face velocities, conservative and positivity preserving (upwind, or a limited MUSCL reconstruction); returns `{ t, x, p: [nt, cells], mass }`. Today `conservationLaw` takes only a flux f(u) with no x or t dependence, and `fokkerPlanck` throws for sigma = 0, so a density carried by a variable velocity field has no Eulerian solver. It would let transport-and-continuity-equations draw the grid solution for every velocity field (today only for the heat flow, through `fokkerPlanck` with sigma = 1). No stand-in written: the figure shows a grid solution only where the engine has one.

### nlp-tasks-1 (2026-12-12)

Stand-in in `content/notes/part-7-application-domains/natural-language-processing/nlp-tasks/_shared/extractive.ts`
(`mmrSelect`), used by `summarisation` (ExtractiveSummary.tsx). TF-IDF, cosine similarities, PageRank and ROUGE in
that module are engine calls (`tfidfVectorize`, `pairwiseSimilarities`, `graph`/`pagerank`, `rougeN`/`rougeL`).

- [ ] **Maximal marginal relevance** (the API for RP-10). `maximalMarginalRelevance(relevance: ArrayLike<number>,
similarity: TensorLike | ((i: number, j: number) => number), { k: number, lambda: number /* in [0, 1] */,
candidates?: number[] }): { order: number[]; gains: number[] }`: greedy selection of k items, each maximising
      lambda * relevance - (1 - lambda) * (largest similarity to an item already picked), the maximum over an empty set
      being 0, ties to the lower index; `gains` is the MMR score of each pick when made (Carbonell and Goldstein, 1998).
      Also inlined in `recommendation-and-retrieval/evaluation/diversified-re-ranking/MmrFigure.tsx`.
- Note for the site (no engine work): `part-4-principles-of-learning/evaluation-metrics/text-metrics/_shared/text.ts`
  still hand-writes BLEU, chrF, ROUGE-N, ROUGE-L and WER, which `omai-engine/metrics` now exports.

### curricula-and-mixtures-1 (2026-12-12)

Stand-ins in `content/notes/part-3-data/data-centric-learning/data-selection-and-valuation/curricula-and-mixtures/_shared/`, used by curricula-and-data-mixtures (SelfPacedLearning.tsx, MixtureWeights.tsx). The data, model, losses and metrics around them are engine calls (`gaussianClasses`, `withLabelNoise`, `linearModel`, `binaryCrossEntropyWithLogits`, `accuracyScore`, `quantile`, `softmax`).

- [ ] **Self-paced learning** in `omai-engine/learn` (beside `activeLearning`): `selfPaced(estimator, data, { loss: (fitted, data) => number[], lambda0?: number, startFraction?: number, growth: number, rounds: number, weighting?: 'hard' | 'linear' | 'log', key? })` returns `{ fitted, rounds: { lambda, weights: number[], fitted }[] }`: each round weights the rows by the self-paced regulariser at the current threshold (hard: `loss < lambda`), refits the estimator on the weighted (or selected) rows, then multiplies lambda by `growth`; `startFraction` sets lambda0 to that quantile of the losses under a fit on all rows (Kumar, Packer and Koller, 2010; Meng, Zhao and Jiang, 2015 for the soft weightings). Stand-in `selfPacedRounds` in `self-paced.ts` (hard weights only).
- [ ] **Mixture sampling weights** in `omai-engine/data` (beside `weightedRandomSampler`): `temperatureWeights(sizes, T)` (`softmax(log sizes / T)`; Arivazhagan et al., 2019) and `unimaxWeights(sizes, budget, maxEpochs)` (Chung et al., 2023: sources from smallest to largest each take the even share of the remaining budget or `maxEpochs` passes, whichever is smaller), both returning weights that sum to one, plus `epochsPerSource(weights, sizes, budget)`. Stand-ins in `mixtures.ts`.

### engine-sweep-2 (2026-12-12)

Swaps: the text-metrics figure (`text-metrics/_shared/text.ts`) now takes every score from `omai-engine/metrics`
(`bleuScore`, `chrfScore`, `rougeN`, `rougeL`, `wordErrorRate`, `characterErrorRate`, `matchErrorRate`,
`wordInformationPreserved`, `wordInformationLost`); the model-quantisation clipping figure quantises with
`quantParams`/`quantise`/`dequantise`/`quantisationError`; a new PTQ figure runs `gptq`, `awq` and `outputError`; the
PinSage walks are `graph` + `randomWalks`. The nlp-tasks-1 note above about text.ts is resolved. What the figures still
compose by hand, and would read from the engine if it returned them:

- [ ] **Per-order detail in the text-metric breakdowns** (`omai-engine/metrics`): `chrfScore` returns no breakdown;
      give it `charPrecision1..N`, `charRecall1..N` (and the averaged `precision`, `recall`) of the best reference.
      `bleuScore` gives `precision1..4` but not the clipped counts; add `matched1..4` and `total1..4`. `rougeN` and
      `rougeL` could add `matches` (clipped n-gram overlap) and `lcs` (subsequence length). Stand-ins in
      `content/notes/part-4-principles-of-learning/evaluation-metrics/text-metrics/_shared/text.ts` (`chrfOrders` from
      `ngramCounts`/`clippedOverlap`/`countTotal`; BLEU counts as precision x total; ROUGE matches from `ngramCounts` and
      `longestCommonSubsequence` on a copy of rouge-score's tokeniser). Used by bleu, chrf, rouge (TextPairExplorer).
- [ ] **Edit operations of a word alignment** (`omai-engine/text`, beside `editCounts`): `editOperations(reference,
hypothesis): { op: 'hit' | 'sub' | 'del' | 'ins'; ref?: T; hyp?: T }[]`, the same alignment `editCounts` counts
      (rapidfuzz tie-breaking, shared prefix and suffix as hits), in order. Stand-in `editOps` in the same text.ts, reading
      `dpTable(..., { kind: 'edit-counts' })`'s `path`, `prefix` and `suffix`. Used by word-and-character-error-rates.
- [ ] **Quantisation with a chosen range, and MSE range setting** (`omai-engine/nn`, beside `quantParams`):
      `quantParams(x, { bits, symmetric, range?: [lo, hi] | number, restricted?: boolean })`, where `range` overrides the
      observed min/max (a number c means [-c, c]) and `restricted` uses the signed range -(2^(b-1) - 1)..2^(b-1) - 1; and
      `mseRange(x, { bits, symmetric, grid?: number | 'golden' }): { range: [number, number]; mse: number }`, the clipping
      range minimising the quantise-dequantise MSE (Nagel et al. 2021's MSE range setting). Stand-ins `clippedParams`
      (spreads `quantParams([-c, c])` and overrides `qmin`) and `bestClip` (grid search) in
      `content/notes/part-8-practice/engineering/inference/_shared/clipping-study.ts`. Used by model-quantisation
      (QuantisationExplorer).
- [ ] **Random-walk visit counts and importance neighbourhoods** (`omai-engine/graph`, beside `randomWalks`):
      `walkVisitCounts(g, start, { walks, length, key, restart? }): Float64Array` (visits per node, start excluded; with
      `restart` the lengths are geometric, so the normalised counts estimate personalised PageRank) and
      `importanceNeighbourhood(g, u, { T, ...walk options }): { nodes: number[]; weights: number[] }` (PinSage's top-T by
      visits with weights summing to one; Ying et al. 2018). Stand-in `visitCounts` in
      `content/notes/part-7-application-domains/recommendation-and-retrieval/pinsage-family/_shared/pin-board-walks.ts`
      (the top-T selection is inline in NeighbourhoodSampling.tsx). Used by pinsage.

### engine-sweep-3 (2026-12-12)

No missing methods. Observation for the owner: `relevanceVectorMachine` (omai-engine/gp) defaults to scikit-learn's Gamma(1e-6, 1e-6) hyperpriors and threshold 1e4, under which the update (gamma + 2 lambda1)/(coef^2 + 2 lambda2) holds an unneeded precision at a finite value (about 1e3 on noisy sinc data) and keeps 42 of 50 bumps; Tipping's flat priors (all four set to 0) with threshold 1e6 keep 6. relevance-vector-machine (RvmFit.tsx via gaussian-processes/_shared/relevance-vector.ts) passes the flat setting explicitly. A documented "tipping" preset, or a note in the JSDoc, would save the next caller the search.

### render pass (2026-12-13)

- [ ] **`fitLinear` throws on separable binary data when `alpha` is 0** (`omai-engine/linear`, 0.1.15): with
      `alpha: 0` it also builds the Wald table (`glmCovariance` → `bread` → `pinv`), and when the fit runs off to
      infinity the working weights overflow and `pinv` throws `input has a non-finite entry`, so the solution and its
      `path` never come back. Expected: the fit returns (with `converged: false`) and the table is left out or filled with
      NaN when the working weights are not finite. Repro: x = [-2, -1, 0, 1, 2], y = [0, 0, 0, 1, 1], binomial,
      `link: 'cloglog'`, `solver: 'irls'`, `maxIter: 12`, `tol: 1e-10`, start intercept 0, coef 0 (also logit from
      intercept 3, coef -3). Site workaround: `alpha: Number.MIN_VALUE` in `irls` of
      `content/notes/part-5-learning-paradigms/supervised-learning/generalised-linear-models/_shared/glm.ts` (iterates
      identical to 12 significant figures where 0.1.15 did not throw). Crashed IrlsContour on
      iteratively-reweighted-least-squares with the separable data selected.

### beta-calibration (2026-12-13)

- [ ] **learn.plattScaling: plain maximum-likelihood targets.** `plattScaling` always fits Platt's smoothed targets
      (N₊ + 1)/(N₊ + 2) and 1/(N₋ + 2), computed from the summed weights. Logistic calibration as Kull, Silva Filho and
      Flach compare it (AISTATS 2017) is the plain maximum-likelihood fit on the 0/1 labels, and in a density-weighted fit
      (each score cell entered once as a positive and once as a negative, weighted by its probability mass) the smoothing
      depends on the scale of the weights. The beta-calibration note's "best logistic map" therefore uses
      `linearModel({ family: 'binomial' })` with weights instead (`classifier-calibration/_shared/betaScores.ts`,
      `bestLogisticMap`). Sketch:

  ```ts
  plattScaling(scores, labels, { weights, targets: 'platt' | 'labels' }) // default 'platt' (today's behaviour)
  ```

### image-preprocessing (2026-12-13)

- [ ] **`signal/image.resize`: area averaging and more interpolation kernels.** `resize` takes `order: 0 | 1` with an
      optional Gaussian pre-filter. Missing: area averaging (OpenCV's `INTER_AREA`, Pillow's `BOX`: each output pixel the
      exact area-weighted mean of the source pixels under it, for any factor, not only integers), bicubic (Keys, a = −0.5
      or −0.75) and Lanczos-3, the kernels Pillow scales by the factor when shrinking (its anti-aliasing). Sketch:

  ```ts
  resize(x, outputShape, {
    kernel: 'nearest' | 'linear' | 'area' | 'cubic' | 'lanczos3',
    antiAliasing: 'gaussian' | 'kernel' | false,
  })
  // 'kernel': stretch the interpolation kernel by the shrink factor (Pillow, torchvision antialias=True)
  ```

  Stand-in `areaAverage` (integer factors only, `reshape` then `mean`) in
  `content/notes/part-3-data/data-by-modality/image-data/image-preprocessing/_shared/preprocess.ts`. Used by
  image-preprocessing (DownsamplingAliasing).

- [ ] **`vision`: fitting an image to a target shape.** `centerCrop(x, [h, w], { shift? })`, `letterbox(x, [h, w], {
fill, align: 'centre' | 'top-left' })` returning `{ image, scale, offset }` (so boxes and keypoints can be mapped with
      `scaleBoxes` and back), and `resizeShorterSide(x, side)`, as torchvision's `CenterCrop`, `Resize(int)` and YOLO's
      letterbox. Stand-in `fitToShape` (composed from `resize`, `slice` and `pad`) in the same file. Used by
      image-preprocessing (FitToShape).
- [ ] **`vision`: sliding tiles with overlap.** `tileGrid(width, height, { tile, overlap, edge: 'pad' | 'shift' })`
      returning the tile boxes, the per-pixel coverage count and the padding, plus `stitchTiles` that merges per-tile
      outputs (average or crop to the tile centres), as SAHI and whole-slide pipelines do. `anyResolutionGrid` covers
      InternVL's non-overlapping grids only. Stand-in `tileStarts` and `tiling` in the same file. Used by
      image-preprocessing (TilingOverlap).
- [ ] **A zone-plate test image** (`datasets` or `vision`): `zonePlate(size, { maxFrequency })`, the circular chirp
      0.5 + 0.5 cos(π r² / (2R)) whose local frequency r / (2R) shows aliasing of any resampler at a glance. Built inline
      as `zonePlate` in the same file.
