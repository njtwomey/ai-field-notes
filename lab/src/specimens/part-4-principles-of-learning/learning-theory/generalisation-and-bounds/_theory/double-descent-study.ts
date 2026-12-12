/**
 * The double-descent study behind `DoubleDescentSpecimen`, composed from omai-engine: random ReLU or Fourier features of
 * Gaussian inputs (matmul, relu, cos), output weights by `lstsq` (the minimum-norm solution once p ≥ n; ridge by the
 * augmented system), and the test error, training error and weight norm per feature count p over repeated training
 * sets and feature maps. Runs in double-descent.worker.ts.
 */
import { lstsq } from 'omai-engine/numerics/linalg'
import { Generator, keyFromPath } from 'omai-engine/random'
import {
  add,
  concat,
  cos,
  eye,
  item,
  matmul,
  mul,
  norm,
  relu,
  reshape,
  tensor,
  type Value,
  toFlat,
  transpose,
  zeros,
} from 'omai-engine/tensor'

export type FeatureKind = 'relu' | 'fourier'

export interface DoubleDescentInput {
  readonly n: number
  readonly dimension: number
  readonly noise: number
  readonly kind: FeatureKind
  readonly ridge: number
  readonly repeats: number
  readonly seed: number
}

export interface DoubleDescentResult {
  readonly features: number[]
  readonly n: number
  readonly testError: number[]
  readonly testErrorMedian: number[]
  readonly trainError: number[]
  readonly weightNorm: number[]
  /** The error of predicting 0: the mean square of the test targets. */
  readonly nullError: number
  /** The fit of the first repeat at each p along a line through input space, against the truth. */
  readonly slice: { readonly t: number[]; readonly truth: number[]; readonly fits: number[][] }
}

/** The feature counts: from 1 to 6n in steps of about 12%, every count within 5 of n, and 6n. */
export function featureCounts(n: number, max = 6 * n): number[] {
  const out = new Set<number>()
  for (let p = 1; p <= max; p = Math.max(p + 1, Math.round(p * 1.12))) out.add(p)
  for (let p = Math.max(1, n - 5); p <= n + 5; p++) out.add(p)
  out.add(max)
  return [...out].filter((p) => p <= max).sort((a, b) => a - b)
}

const TEST = 1000
const SLICE = 121

const unit = (v: readonly number[]) => {
  const s = Math.hypot(...v)
  return v.map((x) => x / s)
}

/** Features of rows x [m, d] under directions a [p, d] and phases b [p], scaled by 1/√p. */
function features(x: Value, a: Value, b: Value, kind: FeatureKind, d: number, p: number): Value {
  const z = mul(matmul(x, transpose(a)), 1 / Math.sqrt(d))
  return kind === 'relu' ? mul(relu(z), 1 / Math.sqrt(p)) : mul(cos(add(z, b)), Math.SQRT2 / Math.sqrt(p))
}

export function doubleDescent(
  input: DoubleDescentInput,
  progress: (fraction: number) => void = () => {},
): DoubleDescentResult {
  const { n, dimension: d, noise, kind, ridge, repeats, seed } = input
  const path = (...parts: (string | number)[]) => new Generator(keyFromPath(0, 'double-descent', seed, ...parts))
  const beta = unit(Array.from(toFlat(path('beta').normal([d]))))
  const gamma = unit(Array.from(toFlat(path('gamma').normal([d]))))
  const f = (row: ArrayLike<number>) => {
    let a = 0
    let b = 0
    for (let k = 0; k < d; k++) {
      a += beta[k] * row[k]
      b += gamma[k] * row[k]
    }
    return (a + Math.sin(2 * b)) / Math.SQRT2
  }
  const rows = (flat: ArrayLike<number>, m: number) =>
    Array.from({ length: m }, (_, i) => Array.from({ length: d }, (_, k) => flat[i * d + k]))
  const xTest = rows(toFlat(path('test').normal([TEST, d])), TEST)
  const yTest = xTest.map(f)
  const nullError = yTest.reduce((s, v) => s + v * v, 0) / TEST
  const t = Array.from({ length: SLICE }, (_, i) => -3 + (6 * i) / (SLICE - 1))
  const u = unit(beta.map((v, k) => v + gamma[k]))
  const xSlice = t.map((s) => u.map((v) => s * v))
  const truth = xSlice.map(f)
  const testT = tensor(xTest)
  const sliceT = tensor(xSlice)
  // Repeat r has its own training set (the same at every p) and its own feature map (nested across p).
  const sets = Array.from({ length: repeats }, (_, r) => {
    const x = rows(toFlat(path('train', r).normal([n, d])), n)
    const e = toFlat(path('noise', r).normal([n]))
    const y = x.map((row, i) => f(row) + noise * e[i])
    return { x: tensor(x), y, yT: reshape(tensor(y), [n, 1]) }
  })
  const featureList = featureCounts(n)
  const maxP = featureList[featureList.length - 1]
  const maps = Array.from({ length: repeats }, (_, r) => ({
    a: Array.from(toFlat(path('map', r, 'directions').normal([maxP, d]))),
    b: Array.from(toFlat(path('map', r, 'phases').uniform([maxP], 0, 2 * Math.PI))),
  }))
  const testError: number[] = []
  const testErrorMedian: number[] = []
  const trainError: number[] = []
  const weightNorm: number[] = []
  const fits: number[][] = []
  featureList.forEach((p, k) => {
    const errors: number[] = []
    let te = 0
    let tr = 0
    let wn = 0
    for (let r = 0; r < repeats; r++) {
      const a = reshape(tensor(maps[r].a.slice(0, p * d)), [p, d])
      const b = tensor(maps[r].b.slice(0, p))
      const { x, y, yT } = sets[r]
      const phi = features(x, a, b, kind, d, p)
      const w =
        ridge > 0
          ? lstsq(concat([phi, mul(eye(p), Math.sqrt(ridge))], 0), concat([yT, zeros([p, 1])], 0))
          : lstsq(phi, yT)
      const pred = toFlat(matmul(features(testT, a, b, kind, d, p), w))
      const fitted = toFlat(matmul(phi, w))
      let e = 0
      for (let i = 0; i < TEST; i++) e += (pred[i] - yTest[i]) ** 2 / TEST
      let e0 = 0
      for (let i = 0; i < n; i++) e0 += (fitted[i] - y[i]) ** 2 / n
      errors.push(e)
      te += e / repeats
      tr += e0 / repeats
      wn += item(norm(w)) / repeats
      if (r === 0) fits.push(Array.from(toFlat(matmul(features(sliceT, a, b, kind, d, p), w))))
    }
    errors.sort((p1, p2) => p1 - p2)
    testError.push(te)
    testErrorMedian.push(errors[Math.floor((errors.length - 1) / 2)])
    trainError.push(tr)
    weightNorm.push(wn)
    progress((k + 1) / featureList.length)
  })
  return {
    features: featureList,
    n,
    testError,
    testErrorMedian,
    trainError,
    weightNorm,
    nullError,
    slice: { t, truth, fits },
  }
}
