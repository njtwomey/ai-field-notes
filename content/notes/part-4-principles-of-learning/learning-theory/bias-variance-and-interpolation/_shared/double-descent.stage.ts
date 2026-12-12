/**
 * The random-features study behind `DoubleDescentExplorer`, in the site's stage worker, composed from omai-engine:
 * n noisy training points xᵢ ~ N(0, I_d) with yᵢ = f(xᵢ) + σεᵢ and f(x) = (βᵀx + sin(2γᵀx))/√2 for fixed random unit
 * directions β and γ; p random features (ReLU max(0, aⱼᵀx/√d) or Fourier √2 cos(aⱼᵀx/√d + bⱼ), aⱼ ~ N(0, I_d), bⱼ
 * uniform on [0, 2π), all scaled by 1/√p); output weights by least squares (`lstsq`, the minimum-norm solution once
 * p ≥ n) or ridge (least squares on the design stacked over √λ I); errors and weight norms averaged over repeats, each
 * with its own training set and feature map; and the fits of the first repeat along a slice t·(β + γ)/‖β + γ‖.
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
  maximum,
  mean,
  mul,
  norm,
  outer,
  reshape,
  sin,
  square,
  sub,
  tensor,
  toFlat,
  transpose,
  type Value,
  zeros,
} from 'omai-engine/tensor'

/** The feature map. */
export type FeatureKind = 'relu' | 'fourier'

/** The study's settings. */
export interface StudyInput {
  readonly n: number
  readonly dimension: number
  readonly noise: number
  readonly kind: FeatureKind
  readonly ridge: number
  readonly repeats: number
  readonly test: number
  readonly slice: number
  readonly seed: number
}

/** Errors and weight norms per feature count, and the first repeat's fits along the slice (`fits` is [features, slice]). */
export interface StudyResult {
  readonly features: number[]
  readonly testError: number[]
  readonly trainError: number[]
  readonly weightNorm: number[]
  readonly slice: { readonly t: number[]; readonly truth: number[]; readonly fits: number[] }
}

/** The feature counts: from 1 to 6n in steps of about 12%, every count within 5 of the threshold n, and 6n itself. */
export function featureCounts(n: number, max = 6 * n): number[] {
  const out = new Set<number>()
  for (let p = 1; p <= max; p = Math.max(p + 1, Math.round(p * 1.12))) out.add(p)
  for (let p = Math.max(1, n - 5); p <= n + 5; p++) out.add(p)
  out.add(max)
  return [...out].filter((p) => p <= max).sort((a, b) => a - b)
}

/** Run the study, reporting the share of feature counts done. */
export function doubleDescentStudy(input: StudyInput, progress: (fraction: number) => void): StudyResult {
  const { n, dimension: d, noise, kind, ridge, repeats, test, slice, seed } = input
  const draw = (...path: (string | number)[]) => new Generator(keyFromPath(0, 'double-descent', seed, ...path))
  const unit = (v: Value) => mul(v, 1 / item(norm(v)))
  const beta = unit(draw('beta').normal([d]))
  const gamma = unit(draw('gamma').normal([d]))
  // f(x) = (βᵀx + sin(2γᵀx))/√2 for each row of x.
  const f = (x: Value) => mul(add(matmul(x, beta), sin(mul(matmul(x, gamma), 2))), Math.SQRT1_2)
  const xTest = draw('test').normal([test, d])
  const yTest = f(xTest)
  const t = Array.from({ length: slice }, (_, i) => -3 + (6 * i) / (slice - 1))
  const xSlice = outer(tensor(t), unit(add(beta, gamma)))
  const truth = toFlat(f(xSlice))
  const sets = Array.from({ length: repeats }, (_, r) => {
    const x = draw('train', r).normal([n, d])
    return { x, y: add(f(x), mul(draw('noise', r).normal([n]), noise)) }
  })
  const features = featureCounts(n)
  const testError: number[] = []
  const trainError: number[] = []
  const weightNorm: number[] = []
  const fits: number[] = []
  features.forEach((p, k) => {
    let te = 0
    let tr = 0
    let wn = 0
    for (let r = 0; r < repeats; r++) {
      const g = draw('map', r, p)
      const directions = g.normal([p, d])
      const phases = g.uniform([p], 0, 2 * Math.PI)
      const featuresOf = (x: Value) => {
        const z = mul(matmul(x, transpose(directions)), 1 / Math.sqrt(d))
        const raw = kind === 'relu' ? maximum(z, 0) : mul(cos(add(z, phases)), Math.SQRT2)
        return mul(raw, 1 / Math.sqrt(p))
      }
      const { x, y } = sets[r]
      const phi = featuresOf(x)
      const w =
        ridge > 0 ? lstsq(concat([phi, mul(eye(p), Math.sqrt(ridge))], 0), concat([y, zeros([p])], 0)) : lstsq(phi, y)
      te += item(mean(square(sub(matmul(featuresOf(xTest), w), yTest)))) / repeats
      tr += item(mean(square(sub(matmul(phi, w), y)))) / repeats
      wn += item(norm(w)) / repeats
      if (r === 0) fits.push(...toFlat(reshape(matmul(featuresOf(xSlice), w), [slice])))
    }
    testError.push(te)
    trainError.push(tr)
    weightNorm.push(wn)
    progress((k + 1) / features.length)
  })
  return { features, testError, trainError, weightNorm, slice: { t, truth, fits } }
}
