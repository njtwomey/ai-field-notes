/**
 * The black-box VI studies of the variational specimens, composed from omai-engine: three normalised 2-d targets
 * (omai dists), Gaussian variational families as `multivariateNormalFromOutput` (the mean, then the lower Cholesky
 * factor row by row with its diagonal as logs; mean field holds the off-diagonal at 0), ELBO gradients from
 * `pathwiseGradient` (plus the closed-form entropy gradient) or `scoreFunctionGradient` (with a leave-one-out
 * baseline), and Adam from omai-engine/optim. Runs in vi.worker.ts.
 */
import { mixture, multivariateNormalFromOutput } from 'omai-engine/dists/compose'
import { type Distribution, multivariateNormal, normal } from 'omai-engine/dists'
import { adam, applyUpdates } from 'omai-engine/optim'
import { foldIn, type Key, keyFromPath } from 'omai-engine/random'
import { pathwiseGradient, scoreFunctionGradient } from 'omai-engine/sampling'
import {
  add,
  asTensor,
  concat,
  exp,
  linspace,
  mul,
  square,
  sub,
  sum,
  take,
  tensor,
  type TensorLike,
  toArray,
  toFlat,
  type Value,
} from 'omai-engine/tensor'

export type Box = { x: [number, number]; y: [number, number] }
export const TARGET_NAMES = ['correlated Gaussian', 'banana', 'two-mode mixture'] as const
export type TargetName = (typeof TARGET_NAMES)[number]
export type Family = 'mean-field' | 'full-rank'
export type Estimator = 'reparameterisation' | 'score'

/** Column i of points [..., 2], as [...]. */
const col = (x: Value, i: number) => {
  const axis = x.shape.length - 1
  return sum(take(x, [i], axis), axis)
}

const GAUSSIAN = multivariateNormal([0.5, -0.5], {
  covariance: [
    [1, 0.85],
    [0.85, 1],
  ],
})
const MIXTURE = mixture({ probs: [0.5, 0.5] }, [
  multivariateNormal([-1.8, -1], {
    covariance: [
      [0.49, 0],
      [0, 0.49],
    ],
  }),
  multivariateNormal([1.8, 1], {
    covariance: [
      [0.49, 0],
      [0, 0.49],
    ],
  }),
])
/** The banana: θ₀ ~ N(0, a²), θ₁ | θ₀ ~ N(b(θ₀² − a²), 1), a = 1, b = 0.7. */
const banana = (x: Value) =>
  add(normal(0, 1).logProb(col(x, 0)), normal(mul(0.7, sub(square(col(x, 0)), 1)), 1).logProb(col(x, 1)))

/** Each target's normalised log density of points [..., 2] (log Z = 0), and the box it is drawn in. */
export const TARGETS: Record<TargetName, { logProb: (x: TensorLike) => Value; box: Box }> = {
  'correlated Gaussian': { logProb: (x) => GAUSSIAN.logProb(x), box: { x: [-3.5, 4], y: [-4, 3.5] } },
  banana: { logProb: (x) => banana(asTensor(x)), box: { x: [-3.5, 3.5], y: [-2.5, 6] } },
  'two-mode mixture': { logProb: (x) => MIXTURE.logProb(x), box: { x: [-4.5, 4.5], y: [-3.5, 3.5] } },
}

/** The family's distribution of its parameter vector (4 values for mean field, 5 for full rank). */
export function qOf(family: Family, raw: TensorLike): Distribution {
  if (family === 'full-rank') return multivariateNormalFromOutput(raw, 2)
  const r = asTensor(raw)
  return multivariateNormalFromOutput(concat([take(r, [0, 1, 2], 0), tensor([0]), take(r, [3], 0)], 0), 2)
}

/** q = N(mean, sd² I) as the family's parameters. */
export const parametersOf = (family: Family, mean: [number, number], sd = 1): number[] =>
  family === 'full-rank'
    ? [mean[0], mean[1], Math.log(sd), 0, Math.log(sd)]
    : [mean[0], mean[1], Math.log(sd), Math.log(sd)]

/** The indices of the log-diagonal entries, where the entropy's gradient is 1. */
const LOG_DIAGONAL: Record<Family, number[]> = { 'mean-field': [2, 3], 'full-rank': [2, 4] }

/**
 * One stochastic ELBO gradient at λ from S draws: the pathwise gradient of E[log p] plus the entropy's, or the score
 * function of log p − log q (q held at λ) with a leave-one-out baseline (none when S < 2 is asked for one draw).
 */
export function elboGradient(
  target: TargetName,
  family: Family,
  lambda: readonly number[],
  estimator: Estimator,
  samples: number,
  key: Key,
  baseline: 'none' | 'leave-one-out' = 'leave-one-out',
): Float64Array {
  const logp = TARGETS[target].logProb
  const dist = (p: Record<'raw', Value>) => qOf(family, p.raw)
  const params = { raw: [...lambda] }
  if (estimator === 'reparameterisation') {
    const g = Float64Array.from(pathwiseGradient({ dist, fn: logp, params, key, n: samples }).gradient.raw)
    for (const i of LOG_DIAGONAL[family]) g[i] += 1
    return g
  }
  const q = qOf(family, [...lambda])
  return Float64Array.from(
    scoreFunctionGradient({ dist, fn: (x) => sub(logp(x), q.logProb(x)), params, key, n: samples, baseline }).gradient
      .raw,
  )
}

/** A Monte Carlo ELBO E_q[log p − log q] at λ from `draws` draws. */
export function elboEstimate(
  target: TargetName,
  family: Family,
  lambda: readonly number[],
  draws: number,
  key: Key,
): number {
  const q = qOf(family, [...lambda])
  const x = q.sample(key, [draws])
  const f = toFlat(sub(TARGETS[target].logProb(x), q.logProb(x)))
  let s = 0
  for (const v of f) s += v
  return s / draws
}

export interface BbviInput {
  readonly target: TargetName
  readonly family: Family
  readonly estimator: Estimator
  readonly samples: number
  readonly lr: number
}
export interface BbviRun {
  readonly input: BbviInput
  /** The kept steps: every EVERY-th of STEPS. */
  readonly index: number[]
  readonly lambdas: number[][]
  readonly means: [number, number][]
  /** The optimiser-sized ELBO estimate (S draws) and a 500-draw one at each kept step. */
  readonly noisy: number[]
  readonly accurate: number[]
}
export const STEPS = 600
export const EVERY = 10

/**
 * Adam on stochastic ELBO gradients from q = N(0, I), the step size η₀ / (1 + t/100). Each kept step records λ, the
 * mean of q, an ELBO estimate from S fresh draws (the noise the optimiser works with) and one from 500 draws.
 */
export function bbviRun(input: BbviInput): BbviRun {
  const { target, family, estimator, samples, lr } = input
  const opt = adam({ learningRate: (t: number) => lr / (1 + t / 100) })
  let params: { raw: Value } = { raw: tensor(parametersOf(family, [0, 0])) }
  let state = opt.init(params)
  const out = {
    input: { target, family, estimator, samples, lr },
    index: [] as number[],
    lambdas: [] as number[][],
    means: [] as [number, number][],
    noisy: [] as number[],
    accurate: [] as number[],
  }
  const keep = (t: number, lambda: number[]) => {
    out.index.push(t)
    out.lambdas.push(lambda)
    out.means.push([lambda[0], lambda[1]])
    out.noisy.push(elboEstimate(target, family, lambda, Math.max(2, samples), keyFromPath(0, 'bbvi', 'noisy', t)))
    out.accurate.push(elboEstimate(target, family, lambda, 500, keyFromPath(0, 'bbvi', 'elbo', t)))
  }
  for (let t = 0; t <= STEPS; t++) {
    const lambda = Array.from(toFlat(params.raw))
    if (t % EVERY === 0) keep(t, lambda)
    if (t === STEPS) break
    const g = elboGradient(target, family, lambda, estimator, samples, keyFromPath(0, 'bbvi', 'grad', t))
    // Adam descends: the gradient of −ELBO.
    const step = opt.update({ raw: tensor(Array.from(g, (v) => -v)) }, state, params)
    state = step.state
    params = applyUpdates(params, step.updates) as { raw: Value }
  }
  return out satisfies BbviRun
}

/** A density on an n × n grid over a box: rows over y, columns over x. */
export function densityGrid(logProb: (x: TensorLike) => Value, box: Box, n = 80) {
  const x = Array.from(toFlat(linspace(box.x[0], box.x[1], n)))
  const y = Array.from(toFlat(linspace(box.y[0], box.y[1], n)))
  const points = y.flatMap((v) => x.map((u) => [u, v]))
  const z = toFlat(exp(logProb(points)))
  return { x, y, z: y.map((_, i) => Array.from(z.slice(i * n, (i + 1) * n))) }
}

// ── Gradient variance ──────────────────────────────────────────────────────────────────────────────────────────────

export const S_GRID = [1, 2, 3, 4, 8, 16, 32, 64]
export const VARIANCE_ESTIMATORS = [
  { name: 'reparameterisation', estimator: 'reparameterisation', baseline: 'none', min: 1 },
  { name: 'score, no baseline', estimator: 'score', baseline: 'none', min: 1 },
  { name: 'score, leave-one-out baseline', estimator: 'score', baseline: 'leave-one-out', min: 2 },
] as const
export interface VarianceInput {
  readonly target: TargetName
  readonly shift: number
}
export interface VarianceLine {
  readonly name: string
  readonly x: number[]
  readonly y: number[]
}
const REPEATS = 100

/**
 * The total variance Σᵢ Var ĝᵢ of each estimator at a mean-field q = N((s, −s), I), from 100 repeats per draw count S;
 * at S = 1 (the estimators need two draws) it is the single-draw variance the estimator reports from 1000 draws.
 */
export function gradientVarianceStudy(input: VarianceInput, progress?: (fraction: number) => void): VarianceLine[] {
  const lambda = parametersOf('mean-field', [input.shift, -input.shift])
  const dist = (p: Record<'raw', Value>) => qOf('mean-field', p.raw)
  const logp = TARGETS[input.target].logProb
  const q = qOf('mean-field', lambda)
  const total = VARIANCE_ESTIMATORS.length * S_GRID.length
  let done = 0
  return VARIANCE_ESTIMATORS.map((e) => {
    const xs = S_GRID.filter((S) => S >= e.min)
    const ys = xs.map((S) => {
      const key = keyFromPath(0, 'grad-var', e.name, S)
      let v = 0
      if (S === 1) {
        const options = { dist, params: { raw: lambda }, key, n: 10 * REPEATS }
        const est =
          e.estimator === 'reparameterisation'
            ? pathwiseGradient({ ...options, fn: logp })
            : scoreFunctionGradient({ ...options, fn: (x) => sub(logp(x), q.logProb(x)), baseline: 'none' })
        for (const s of est.variance.raw) v += s
      } else {
        const gs = Array.from({ length: REPEATS }, (_, r) =>
          elboGradient(input.target, 'mean-field', lambda, e.estimator, S, foldIn(key, r), e.baseline),
        )
        for (let i = 0; i < lambda.length; i++) {
          const m = gs.reduce((a, g) => a + g[i], 0) / REPEATS
          v += gs.reduce((a, g) => a + (g[i] - m) ** 2, 0) / (REPEATS - 1)
        }
      }
      progress?.(++done / total)
      return v
    })
    return { name: e.name, x: xs, y: ys }
  })
}

/** The worker's two jobs. */
export type ViJob = ({ kind: 'bbvi' } & BbviInput) | ({ kind: 'variance' } & VarianceInput)
export type ViResult = { kind: 'bbvi'; run: BbviRun } | { kind: 'variance'; lines: VarianceLine[] }
export function viJob(job: ViJob, progress?: (fraction: number) => void): ViResult {
  return job.kind === 'bbvi'
    ? { kind: 'bbvi', run: bbviRun(job) }
    : { kind: 'variance', lines: gradientVarianceStudy(job, progress) }
}

/** Rows of a [n, 2] draw as arrays (for checks). */
export const rowsOf = (x: TensorLike) => toArray(asTensor(x)) as number[][]
