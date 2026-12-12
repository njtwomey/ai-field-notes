/**
 * The explanation showcase's computations (omai-engine/explain): the attribution data, the tree models (omai's random
 * forest or decision tree, as `TreeModel`s of P(y = 1)) or the MLP of `network.ts` as one explained model, five local
 * attributions of one row, KernelSHAP's error against exact Shapley values as the coalitions grow, and permutation
 * importance with partial dependence and ICE curves. The fits and the studies run in `showcase.worker.ts`; the local
 * attributions are cheap enough for the page.
 */
import { randomForestClassifier } from 'omai-engine/ensembles'
import {
  ensembleTreeShap,
  integratedGradients,
  interventionalValue,
  kernelShap,
  lime,
  partialDependence,
  permutationImportance,
  shapleyValues,
  smoothGrad,
} from 'omai-engine/explain'
import { defineEstimator, type FittedFacts, type Scorer, type Verbs } from 'omai-engine/learn'
import { foldIn, keyFromPath, normal } from 'omai-engine/random'
import { asTensor, tensor, toFlat, type Tensor, type TensorLike } from 'omai-engine/tensor'
import { decisionTreeClassifier, treeModel, treePredict, type TreeModel } from 'omai-engine/trees'
import { mlpForward, mlpModel, type Mlp } from './network'

export const D = 6
export const BACKGROUND = 30

/**
 * Six standard normal features and y = 1 when 2x₁ − 1.5x₂ + 1.5x₃x₄ + noise · N(0, 1) > 0: main effects on x₁ and x₂,
 * an interaction x₃x₄ with no main effect, and two irrelevant features.
 */
export function attributionData(seed: number, n: number, noise: number, stream: string) {
  const key = keyFromPath(seed, 'lab/explain/attribution-task', stream)
  const z = toFlat(normal(foldIn(key, 0), [n, D]))
  const e = toFlat(normal(foldIn(key, 1), [n]))
  const x: number[][] = []
  const y: number[] = []
  for (let i = 0; i < n; i++) {
    const r = Array.from({ length: D }, (_, j) => z[i * D + j] ?? 0)
    const [a = 0, b = 0, c = 0, d = 0] = r
    x.push(r)
    y.push(2 * a - 1.5 * b + 1.5 * c * d + noise * (e[i] ?? 0) > 0 ? 1 : 0)
  }
  return { x, y }
}

export type ModelKind = 'forest' | 'tree' | 'mlp'
export type TreeSetup = {
  model: 'forest' | 'tree'
  n: number
  noise: number
  seed: number
  trees: number
  depth: number
}

/** An explained model as plain data: tree models of P(y = 1), or the MLP whose logit is explained. */
export type ExplainedModel = { kind: 'trees'; trees: TreeModel[] } | { kind: 'mlp'; net: Mlp }

/** Fit the forest or the tree on a setup's data; each tree as a `TreeModel` of P(y = 1). */
export function fitTrees(s: TreeSetup): TreeModel[] {
  const data = attributionData(s.seed, s.n, s.noise, 'train')
  if (s.model === 'forest') {
    const fitted = randomForestClassifier({ nEstimators: s.trees, maxDepth: s.depth }).fit(data, {
      key: keyFromPath(s.seed, 'lab/explain/forest'),
    })
    return fitted.params.trees.map((t) => treeModel(t, 1))
  }
  return [treeModel(decisionTreeClassifier({ maxDepth: s.depth }).fit(data).params, 1)]
}

/** The explained output of every row: the mean of the trees' P(y = 1), or the MLP's logit. */
export function predictorOf(model: ExplainedModel): (x: TensorLike) => Tensor {
  if (model.kind === 'mlp') return (x) => tensor(Array.from(toFlat(mlpForward(model.net, asTensor(x)))))
  return (x) => {
    const outs = model.trees.map((t) => toFlat(treePredict(t, x)))
    const n = outs[0]?.length ?? 0
    return tensor(
      Array.from({ length: n }, (_, i) => outs.reduce((a, o) => a + (o[i] ?? 0), 0) / Math.max(1, outs.length)),
    )
  }
}

export const quantityOf = (model: ExplainedModel | null) => (model?.kind === 'mlp' ? 'logit of P(y = 1)' : 'P(y = 1)')

const columnStats = (rows: readonly (readonly number[])[]) =>
  Array.from({ length: D }, (_, j) => {
    const col = rows.map((r) => r[j] ?? 0)
    const m = col.reduce((a, b) => a + b, 0) / Math.max(1, col.length)
    const sd = Math.sqrt(col.reduce((a, b) => a + (b - m) ** 2, 0) / Math.max(1, col.length)) || 1
    return { m, sd }
  })

export const METHOD_KEYS = ['tree', 'kernel', 'lime', 'ig', 'smooth'] as const
export type MethodKey = (typeof METHOD_KEYS)[number]

export type LocalAttributions = {
  out: Record<MethodKey, number[] | null>
  base: number
  output: number
  limeScore: number
  /** Integrated gradients' completeness gap (NaN for trees). */
  delta: number
}

/**
 * Five attributions of row x: TreeSHAP (trees), exact KernelSHAP on the first 30 training rows as background, LIME's
 * slope per standard deviation times the row's offset from the training mean in standard deviations, and, for the MLP,
 * integrated gradients and SmoothGrad × (x − x̄) from the background mean.
 */
export function localAttributions(
  model: ExplainedModel,
  x: readonly number[],
  training: readonly (readonly number[])[],
  focus: number,
): LocalAttributions {
  const f = predictorOf(model)
  const background = training.slice(0, BACKGROUND).map((r) => [...r])
  const backgroundMean = columnStats(background).map((c) => c.m)
  const stats = columnStats(training)
  const row = [...x]
  const kernel = kernelShap(f, [row], background, { key: keyFromPath(focus, 'lab/explain/kernel') })
  const local = lime(
    f,
    row,
    training.map((r) => [...r]),
    {
      nSamples: 1000,
      nFeatures: D,
      key: keyFromPath(focus, 'lab/explain/lime'),
    },
  )
  const limeSlope = new Array<number>(D).fill(0)
  for (const [j, w] of local.weights) limeSlope[j] = w
  const out: Record<MethodKey, number[] | null> = {
    tree: model.kind === 'trees' ? [...(ensembleTreeShap(model.trees, [row]).values[0] ?? [])] : null,
    kernel: [...(kernel.values[0] ?? [])],
    lime: limeSlope.map((w, j) => (w * (row[j]! - (stats[j]?.m ?? 0))) / (stats[j]?.sd ?? 1)),
    ig: null,
    smooth: null,
  }
  let delta = Number.NaN
  if (model.kind === 'mlp') {
    const g = mlpModel(model.net)
    const ig = integratedGradients(g, [row], { baseline: backgroundMean, nSteps: 64 })
    out.ig = Array.from(toFlat(ig.attributions))
    delta = ig.delta[0] ?? Number.NaN
    const sg = toFlat(smoothGrad(g, [row], { nSamples: 64, stdev: 0.3, key: keyFromPath(focus, 'lab/explain/smooth') }))
    out.smooth = Array.from(sg, (v, j) => v * (row[j]! - (backgroundMean[j] ?? 0)))
  }
  const output = toFlat(f(tensor([row])))[0] ?? Number.NaN
  return { out, base: kernel.baseValue, output, limeScore: local.score, delta }
}

// ── KernelSHAP against exact Shapley values; the global view ──────────────────────────────────────────────────────────

/** Coalition budgets: below about 12 for six features the sampled coalitions often leave KernelSHAP's system singular. */
export const BUDGETS = [12, 16, 20, 30, 44, 60]

export type ConvergenceInput = {
  kind: 'convergence'
  model: ExplainedModel
  x: number[]
  background: number[][]
  repeats: number
  focus: number
}
export type Convergence = {
  median: number[]
  hi: number[]
  scale: number
  /** Repeats per budget whose sampled coalitions left the regression singular (skipped). */
  failed: number[]
}

/** KernelSHAP's largest error against the exact Shapley values, median and 90th percentile over seeded repeats. */
export function convergence(input: ConvergenceInput, progress?: (f: number) => void): Convergence {
  const f = predictorOf(input.model)
  const row = [input.x]
  const exact = shapleyValues(interventionalValue(f, row, input.background), D)
  const median: number[] = []
  const hi: number[] = []
  const failed: number[] = []
  BUDGETS.forEach((b, k) => {
    const errs: number[] = []
    for (let r = 0; r < input.repeats; r++) {
      try {
        const est =
          kernelShap(f, row, input.background, {
            nSamples: b,
            key: keyFromPath(input.focus, 'lab/explain/kernel-budget', b, r),
          }).values[0] ?? []
        errs.push(Math.max(...est.map((v, i) => Math.abs(v - (exact[i] ?? 0)))))
      } catch {
        // A draw of coalitions that does not pin down the weighted regression.
      }
    }
    errs.sort((a, c) => a - c)
    median.push(errs[Math.floor(errs.length / 2)] ?? Number.NaN)
    hi.push(errs[Math.floor(0.9 * (errs.length - 1))] ?? Number.NaN)
    failed.push(input.repeats - errs.length)
    progress?.((k + 1) / BUDGETS.length)
  })
  return { median, hi, scale: Math.max(...exact.map(Math.abs)), failed }
}

export type GlobalInput = { kind: 'global'; model: ExplainedModel; seed: number; noise: number; feature: number }
export type GlobalView = {
  importance: { mean: number[]; std: number[] }
  grid: number[]
  average: number[]
  /** The first forty ICE curves. */
  ice: number[][]
}

/** The explained model as a fitted regressor, for the inspection functions. */
function fittedOf(model: ExplainedModel) {
  const predict = predictorOf(model)
  return defineEstimator<object, { model: string }, Verbs & FittedFacts>(
    {
      name: 'explained-model',
      kind: 'regressor',
      fit: () => ({ model: model.kind }),
      methods: () => ({ predict, nFeaturesIn: D }),
    },
    {},
  ).fit({ x: [new Array<number>(D).fill(0)], y: [0] })
}

/** Permutation importance (accuracy drop on 1000 fresh rows, five shuffles) and partial dependence with ICE curves. */
export function globalView(input: GlobalInput, progress?: (f: number) => void): GlobalView {
  const test = attributionData(input.seed, 1000, input.noise, 'test')
  const fitted = fittedOf(input.model)
  const threshold = input.model.kind === 'mlp' ? 0 : 0.5
  const accuracy: Scorer = {
    name: 'accuracy',
    response: 'predict',
    score: (f, data) => {
      const p = toFlat(f.predict ? f.predict(data.x) : tensor([]))
      const y = toFlat(asTensor(data.y ?? []))
      let right = 0
      p.forEach((v, i) => {
        if ((v > threshold ? 1 : 0) === y[i]) right++
      })
      return right / Math.max(1, p.length)
    },
  }
  const imp = permutationImportance(fitted, test, {
    scoring: accuracy,
    nRepeats: 5,
    key: keyFromPath(input.seed, 'lab/explain/permutation'),
  })
  progress?.(0.5)
  const pd = partialDependence(fitted, test.x, [input.feature], { gridResolution: 40, percentiles: [0.05, 0.95] })
  return {
    importance: { mean: [...imp.mean], std: [...imp.std] },
    grid: [...(pd.values[0] ?? [])],
    average: [...(pd.average[0] ?? [])],
    ice: (pd.individual[0] ?? []).slice(0, 40).map((r) => [...r]),
  }
}

export type FitInput = TreeSetup & { kind: 'fit' }
