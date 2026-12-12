/**
 * The figure of the transfer-learning overview: one source and one target task, two Gaussian classes each, where the
 * target is the source turned through an angle about the origin. A logistic regression is fitted four ways (target
 * labels only, source labels only, the two pooled, and target labels with a penalty that pulls the weights towards the
 * source fit), and its exact target error is averaged over repeated draws for each number of target labels.
 */
import { gaussianClasses } from 'omai-engine/datasets'
import { linearModel } from 'omai-engine/linear'
import { binaryCrossEntropyWithLogits } from 'omai-engine/losses'
import { ndtr } from 'omai-engine/numerics/special'
import { lbfgs } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import {
  add,
  item,
  matmul,
  mul,
  reshape,
  slice,
  square,
  sub,
  sum,
  tensor,
  toFlat,
  type Value,
} from 'omai-engine/tensor'

/** Numbers of labelled target examples on the horizontal axis, half from each class. */
export const TARGET_SIZES = [2, 4, 8, 16, 32, 64, 128, 256]
/** The ridge penalty of the engine logistic regressions (per-sample scaling, intercept unpenalised). */
export const RIDGE = 0.01

/** A labelled sample: rows [x1, x2] and labels 0 or 1. */
export type Sample = { x: number[][]; y: number[] }
/** A linear classifier: weights w1, w2 and intercept b; it predicts class 1 where w1 x1 + w2 x2 + b > 0. */
export type Linear = [number, number, number]

/** The two class means of a task whose classes lie along the direction at `degrees`, `separation` apart. */
export function classMeans(degrees: number, separation: number): [number, number][] {
  const a = (degrees * Math.PI) / 180
  const h = separation / 2
  return [
    [-h * Math.cos(a), -h * Math.sin(a)],
    [h * Math.cos(a), h * Math.sin(a)],
  ]
}

/** `n` rows, half from each class (unit-variance Gaussians at `means`), from engine gaussianClasses. */
export function drawTask(means: [number, number][], n: number, seed: number, ...path: number[]): Sample {
  const half = Math.max(1, Math.round(n / 2))
  const g = gaussianClasses(keyFromPath(seed, ...path), { means, n: [half, half], sd: 1 })
  const flat = toFlat(g.data.x)
  const x = Array.from({ length: flat.length / 2 }, (_, i) => [flat[2 * i] ?? 0, flat[2 * i + 1] ?? 0])
  return { x, y: Array.from(toFlat(g.data.y), Number) }
}

/** Logistic regression by the engine: a binomial linearModel with a small ridge penalty. */
export function fitLogistic(s: Sample): Linear {
  const fitted = linearModel({ family: 'binomial', alpha: RIDGE }).fit({ x: s.x, y: s.y })
  const [w1 = 0, w2 = 0] = fitted.params.coef
  return [w1, w2, fitted.params.intercept]
}

/**
 * Parameter transfer: logistic regression on the target sample with a Gaussian prior centred on the source fit, the
 * mean cross-entropy plus (λ / 2n)‖θ − θ_S‖² over the weights and intercept θ = (w1, w2, b), so the prior counts as λ
 * examples and fades as the n target labels grow (the linear form of L2-SP). Minimised by engine L-BFGS from the
 * source fit. Stands in for a penalty centre that linearModel lacks (OMAI_ENGINE_GAPS.md, transfer-and-meta-learning-1).
 */
export function fitTowards(s: Sample, source: Linear, lambda: number): Linear {
  const x = tensor(s.x)
  const y = tensor(s.y)
  const centre = tensor([...source])
  const objective = (theta: Value): Value => {
    const w = slice(theta, [0], [2])
    const b = slice(theta, [2], [3])
    const logits = add(reshape(matmul(x, reshape(w, [2, 1])), [s.y.length]), b)
    const pull = mul(lambda / (2 * s.y.length), sum(square(sub(theta, centre))))
    return add(binaryCrossEntropyWithLogits(logits, y), pull)
  }
  const r = lbfgs(objective, [...source], { maxIterations: 200 })
  const [w1 = 0, w2 = 0, b = 0] = toFlat(r.x as Value)
  return [w1, w2, b]
}

/**
 * The exact error of a linear classifier on two equally likely unit-variance Gaussian classes: the mass of each class
 * on the wrong side of the line, ½Φ(−(w·μ₁ + b)/‖w‖) + ½Φ((w·μ₀ + b)/‖w‖), by engine ndtr.
 */
export function exactError(c: Linear, means: [number, number][]): number {
  const [w1, w2, b] = c
  const norm = Math.hypot(w1, w2)
  if (norm === 0) return 0.5
  const [m0 = [0, 0], m1 = [0, 0]] = means
  const s0 = (w1 * m0[0] + w2 * m0[1] + b) / norm
  const s1 = (w1 * m1[0] + w2 * m1[1] + b) / norm
  return 0.5 * item(ndtr(-s1)) + 0.5 * item(ndtr(s0))
}

export type TransferInput = {
  /** Angle between the source and target class directions, in degrees. */
  angle: number
  /** Distance between the two class means of each task, in standard deviations. */
  separation: number
  /** Labelled source examples. */
  sourceSize: number
  /** Strength λ of the pull towards the source weights. */
  lambda: number
  /** Draws averaged for each target size. */
  repeats: number
  seed: number
}

export type TransferStudy = {
  sizes: number[]
  /** Mean exact target error of each method at each target size. */
  targetOnly: number[]
  pooled: number[]
  towards: number[]
  /** The source-only fit uses no target labels: one mean error, the same at every size. */
  sourceOnly: number
  /** The Bayes error of the target task, Φ(−Δ/2). */
  bayes: number
}

/** Learning curves of the four ways to use the source, averaged over `repeats` draws of source and target. */
export function transferStudy(o: TransferInput, progress: (fraction: number) => void = () => {}): TransferStudy {
  const sMeans = classMeans(0, o.separation)
  const tMeans = classMeans(o.angle, o.separation)
  const sizes = TARGET_SIZES
  const totals = { targetOnly: sizes.map(() => 0), pooled: sizes.map(() => 0), towards: sizes.map(() => 0) }
  let sourceOnly = 0
  for (let r = 0; r < o.repeats; r++) {
    const source = drawTask(sMeans, o.sourceSize, o.seed, 1, r)
    const sourceFit = fitLogistic(source)
    sourceOnly += exactError(sourceFit, tMeans)
    sizes.forEach((n, j) => {
      const target = drawTask(tMeans, n, o.seed, 2, r, j)
      const pooled = { x: [...source.x, ...target.x], y: [...source.y, ...target.y] }
      totals.targetOnly[j] = (totals.targetOnly[j] ?? 0) + exactError(fitLogistic(target), tMeans)
      totals.pooled[j] = (totals.pooled[j] ?? 0) + exactError(fitLogistic(pooled), tMeans)
      totals.towards[j] = (totals.towards[j] ?? 0) + exactError(fitTowards(target, sourceFit, o.lambda), tMeans)
    })
    progress((r + 1) / o.repeats)
  }
  const mean = (v: number[]) => v.map((s) => s / o.repeats)
  return {
    sizes,
    targetOnly: mean(totals.targetOnly),
    pooled: mean(totals.pooled),
    towards: mean(totals.towards),
    sourceOnly: sourceOnly / o.repeats,
    bayes: item(ndtr(-o.separation / 2)),
  }
}

/** The first source draw of the study, its logistic fit, and a target sample of 32 rows, for the scatter. */
export function scatterSamples(o: Pick<TransferInput, 'angle' | 'separation' | 'sourceSize' | 'seed'>) {
  const source = drawTask(classMeans(0, o.separation), o.sourceSize, o.seed, 1, 0)
  return { source, sourceFit: fitLogistic(source), target: drawTask(classMeans(o.angle, o.separation), 32, o.seed, 3) }
}

/** The part of the line w1 x1 + w2 x2 + b = 0 inside the square [−r, r]², as x and y arrays (empty if it misses). */
export function boundarySegment(c: Linear, r: number): { x: number[]; y: number[] } {
  const [w1, w2, b] = c
  const hits: [number, number][] = []
  if (Math.abs(w2) > 1e-12) {
    for (const x of [-r, r]) {
      const y = -(w1 * x + b) / w2
      if (Math.abs(y) <= r) hits.push([x, y])
    }
  }
  if (Math.abs(w1) > 1e-12) {
    for (const y of [-r, r]) {
      const x = -(w2 * y + b) / w1
      if (Math.abs(x) <= r) hits.push([x, y])
    }
  }
  const [p, q] = hits
  return p && q ? { x: [p[0], q[0]], y: [p[1], q[1]] } : { x: [], y: [] }
}
