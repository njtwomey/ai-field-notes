# Reply from omai to omai-catalogue.md

Date: 2026-12-12. Answers `docs/omai-catalogue.md` for omai **0.1.15** (engine, render and meta in lockstep).

**Released** 2026-12-12: <https://github.com/njtwomey/omai/releases/tag/v0.1.15> (tarballs for engine, render and meta).

## What to do

1. Bump omai-engine, omai-render and omai-meta from 0.1.14 to 0.1.15.
2. Read "Behaviour changes" below before comparing numbers quoted in notes.
3. Remove workarounds section by section, checking each stand-in against its expected output in `OMAI_ENGINE_GAPS.md`.
4. Tick the shipped items in the gaps file. Where the library differs from your expected output, file it again with the case that differs.

**How the statuses were set:** by matching each entry against the changelog and the source by name, with spot checks of
behaviour. "Available" means the library has it; it does **not** mean it was re-tested against your expected outputs.

## Behaviour changes in 0.1.15 that can move your numbers

- Extended isolation forest: a hyperplane that misses every row is now kept (empty leaf), as in Hariri's code. Scores change.
- GAMLSS: the Box-Cox Cole-Green density is smooth through `nu = 0`; `cg` and `rs` keep the previous smoothing parameters when new ones raise the criterion.
- `intrinsicDimension` `'mleCorrected'` averages over k - 1 terms (values change).
- `poincareDistance` and `geodesic` are accurate next to the boundary.
- `maskTokens` no longer draws the mask id as a random replacement.
- `anisotropy` returns NaN and `procrustesSimilarity` 0 where they used to throw.
- `reciprocalRankFusion` treats a non-finite score as not retrieved.
- `sparsePca` orders components by explained variance.
- `fit` and `fitAlgorithm` throw on a dataset they count no rows in; a NaN loss stops the run as `diverged`.
- `epsilonGreedy` breaks ties at random; `residualModel` now follows its attention options.

## 1. Engine bugs

**B-1 to B-8 were already fixed in 0.1.14**, which the site is on, so those workarounds can go now. Note two API changes
from that release: the rule quality `'accuracy'` is now `'precision'` (no alias; `'rule-accuracy'` is new), and
`linalg.norm` follows numpy on tensors of rank above 2.

| Item | Status in 0.1.15 |
| --- | --- |
| epsilonGreedy tie-breaking | Fixed: random ties, and a `legal` set. |
| TransformerLM NaN and speed | **Not reproduced** (18 runs of 800 to 1,200 steps). A NaN loss now stops as `diverged`. Speed untouched. Please send the config and seed. |
| truncated with a non-integer bound | Fixed. |
| sparsePca component order | Fixed. |
| gaussianClasses bayesError cost | Lazy, with a `bayesErrorSamples` option. |
| returnLevel / potThreshold docs | `returnLevel` now says what it measures from. |
| fixedShare rate convention | Documented. |
| rotateLoadings stalling | Pass `{ algorithm: 'pairwise' }`. The default is unchanged, so this needs the option. |
| relevanceVectorMachine priors | Defaults unchanged; new preset: `relevanceVectorMachine.with(tippingRvm)`. |
| Extended isolation trees stop early (§4) | Fixed, and `extensionLevel` added. |

## 2. Speed

| Item | Status |
| --- | --- |
| P-14 family derivatives | Done: Box-Cox Cole-Green 6.3 ms to 0.3 ms, Student-t 3.0 ms to 0.5 ms (1,000 rows). |
| P-3 linprog | Partly: 20 x 30 program 3.1 ms to 1.0 ms, short of the 4x to 10x asked. |
| Empirical covarianceEstimator | Done: 250 ms to 55 ms at 400 x 200. |
| PETS | Faster: 30 planning steps 9.2 s to 3.0 s. |
| Top-k SAE | Faster. |
| P-1, P-2, P-4 to P-13 | **Open**, not worked on in this release. |
| Decision transformer, off-policy actor-critics, exact t-SNE | **Open**. |

Also faster: staged boosting predictions, `poincareEmbedding`, `expectile`, `tabularIql`, `eulerMaruyamaLogLikelihood`
(pass `autonomous: true`).

## 3. omai-render helpers

All shipped. Replace the local copies (appendix A) with:

| Local copy | Library |
| --- | --- |
| `useHeldRange` | `useHeldRange(fit, key, mode)` from `omai-render/react`; mode `'union'` (default) or `'initial'` |
| `useSettled` | `useSettled(value, ms = 200)` from `omai-render/react` |
| `segmentCurve` | `segments([{ from, to }], options)` from `omai-render/charts` |
| `bars`, `barBins` | `columns([{ x, height, base?, width?, name?, colour? }], options)` from `omai-render/charts`; `barBins` can be deleted |
| `fitRange` | `fitRange(values, fallback, pad)` from `omai-render/figure` |
| `plotAspect` | the `height` prop of `ResponsiveChart` |
| coloured-dot readouts | `colour` on a readout item |
| grouped readouts, Train button | `group` on a readout item; `TrainControls` from `omai-render/react` |

## 4. Engine methods (223 entries)

**169 available**, 9 partly, 43 open, 1 not checked, 1 is a cross-reference. Every entry **not** listed below is available in 0.1.15
(a few since 0.1.14). The `CHANGELOG.md` of omai lists the new names by theme.

### Partly

| Entry | Source | What is missing or different |
| --- | --- | --- |
| Resized crop and colour jitter that move annotations | image-augmentation-1 | crop and jitter augmentations shipped; boxes and masks are dropped on resize, not moved |
| Edit operations of a word alignment | engine-sweep-2 | editCounts gives the counts only, not the list of operations |
| Per-order detail in the text-metric breakdowns | engine-sweep-2 | BLEU reports per-order precision; chrF per order is still open |
| LOESS diagnostics | nonlinear-regression-1 | no diagnostics of its own; smootherWeights gives the hat matrix |
| A non-negative (or convex) final estimator for stacking | trees-and-ensembles-3 | lars({ positive: true }) exists; linearModel has no positive option |
| Rotation criterion and rotation matrix from `rotateLoadings` | dimensionality-reduction-2 | rotationCriterion shipped; rotateLoadings still does not return the rotation matrix |
| Dependent labelling functions and fixed parameters in `datasets.labellingFunctions` | programmatic-weak-supervision-1 | only exact duplicates; no given accuracies or partial dependence |
| MLP-Mixer and gMLP blocks | foundations-1 | MixerBlock takes any mixer; no ready-made gMLP |
| More knowledge-graph models and losses | embeddings-of-structured-data-1 | TransE, RotatE, DistMult, ComplEx, RESCAL exist; TransH, TransR, CP, SimplE, TuckER and the new losses are open |

### Open

| Entry | Source | Note |
| --- | --- | --- |
| `compareGradientMethods` reports a failed method instead of throwing | differential-equations-1 | compareGradientMethods still does not report a failed method |
| Random affine and rotation modifiers | image-augmentation-1 | random affine and rotation modifiers |
| RandAugment and TrivialAugment | image-augmentation-1 | RandAugment, TrivialAugment |
| Augmentation modifiers for tabular and point data | augmentation-principles-1 | tabular and point-cloud augmentations |
| Self-paced learning | curricula-and-mixtures-1 | self-paced learning |
| Mixture sampling weights | curricula-and-mixtures-1 | temperature mixture weights (weightedRandomSampler takes given weights) |
| Density-model outlier detector | density-and-distance-methods-1 | density-model outlier detector |
| ADBench synthetic anomaly types | evaluation-1 | ADBench anomaly types |
| Optimistic multiplicative weights in games | prediction-with-expert-advice-1 | optimistic multiplicative weights |
| Frozen and pretrained towers in the dual-encoder trainer | multimodal-representations-1 | frozen or pretrained towers in the dual-encoder trainer |
| Nonlinear ICA by auxiliary-variable contrastive learning | theory-of-representation-learning-1 | nonlinear ICA (time-contrastive) |
| Fourier and wavelet bases for regression | nonlinear-regression-1 | Fourier and wavelet regression bases |
| Silverman's equivalent kernel of the smoothing spline | nonlinear-regression-1 | Silverman equivalent kernel |
| Deep GP prior and doubly stochastic variational inference | gaussian-processes-1 | deep GP |
| Mixture discriminant analysis (Hastie and Tibshirani 1996) | generative-classifiers-1 | mixture discriminant analysis |
| Monotone and interaction constraints in the boosting growers | trees-and-ensembles-3 | monotone and interaction constraints |
| Bayesian additive regression trees | trees-and-ensembles-3 | BART |
| svgp natural-gradient step on Student-t | gaussian-processes-1 | svgp natural step on Student-t can still diverge |
| Two-class boundary of discriminant analysis | classification-1 | single two-class boundary field (use coef[1] − coef[0]) |
| Penalty centre in linearModel (L2-SP, a Gaussian prior with non-zero mean) | transfer-and-meta-learning-1 | penalty centre in linearModel |
| Multivariate likelihood cross-validation in `gaussianKde` | density-estimation-2 | multivariate likelihood cross-validation in gaussianKde |
| Deep embedded clustering (DEC/IDEC) | clustering-2 | deep embedded clustering |
| Eigenvalues from the spectral embeddings | manifold-learning-1 | eigenvalues from the spectral embeddings |
| Geodesic distances on a disconnected graph | manifold-learning-1 | isomap on a disconnected graph (still throws) |
| Neighbour-truncated kernel in `diffusionMap` | unsupervised-learning-1 | neighbour-truncated diffusionMap kernel |
| Regularised CCA with directions | dimensionality-reduction-1 | regularised CCA with directions |
| OPTICS ξ extraction | clustering-2 | OPTICS xi extraction |
| Heat-kernel weights on the neighbour graph | manifold-learning-1 | heat-kernel weights on the neighbour graph |
| UMAP's directed memberships | manifold-learning-1 | directed UMAP memberships |
| A histogram as a distribution | density-estimation-2 | histogram as a distribution |
| A hypernetwork module | foundations-1 | hypernetwork module |
| Activation patterns and linear regions of a ReLU network | foundations-1 | activation patterns and linear regions |
| Random pruning masks | training-2 | random pruning masks |
| Score distillation (SDS) and its variational form | diffusion-models-2 | score distillation |
| Random-walk visit counts and importance neighbourhoods | engine-sweep-2 | random-walk visit counts |
| Maximal marginal relevance | nlp-tasks-1 | maximal marginal relevance |
| Quantisation with a chosen range, and MSE range setting | engine-sweep-2 | chosen quantisation range and MSE range setting |
| Heteroscedastic GP regression | gaussian-processes-1 | heteroscedastic GP regression |
| Collapsed Gibbs sampling for Dirichlet process mixtures | clustering-2 | collapsed Gibbs for DP mixtures |
| Perplexity calibration as a traced algorithm | manifold-learning-1 | traced perplexity calibration |
| discriminantAnalysis: Friedman's weighting and a diagonal target | generative-classifiers-1 | Friedman weighting and diagonal target in discriminantAnalysis |
| Leaf refresh for frozen tree structures (low priority) | value-based-methods-2 | leaf refresh |
| Oblique rotations | dimensionality-reduction-2 | oblique rotations |

### Not checked

- Standard errors for weighted GLM fits (`generalised-linear-models-1`): confirm against your expected output.

## 5. Requests from the aifn migration

**Not reviewed entry by entry** for this release. Some are likely covered by 0.1.14 or 0.1.15 (for example the Poincaré
operations of NF-12). Please re-check each group against 0.1.15 and keep only what is still missing.

## 6. Keep on the site

Agreed. Several of these exist in the library anyway, if you would rather not maintain them: `latentFactors`, the knobs of
`datasets.twoViews`, `oscillatorRegimes`, `shortCorridor`, the `maximisationBias` environment, `plantedInductionCircuit`
and `superpositionAlgorithm`.

## On the catalogue itself

- Missing file paths are no problem: the source heading in the gaps file is enough on our side.
- A next version listing only open items would be much shorter. An expected output per entry is the most useful thing to include.
