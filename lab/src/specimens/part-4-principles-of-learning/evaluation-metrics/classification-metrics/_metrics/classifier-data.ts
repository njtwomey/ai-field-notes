/**
 * The synthetic binary datasets of the classifier dashboard, with their Bayes truth: omai-engine generators, an exact
 * size and class-1 prevalence (a stratified subsample whose posterior is prior-shifted), and for the anisotropic set an
 * affine map of two Gaussian blobs that carries the posterior along (p'(k | x') = p(k | A⁻¹x')). Adapted from the site's
 * evaluation-metrics dashboard, with each dataset's own knobs.
 */
import { type ClassificationData, type DatasetGenerator, generate, withPrevalence } from 'omai-engine/data'
import { blobs, checkerboard, circles, moons, spirals, xor } from 'omai-engine/datasets'
import { inv } from 'omai-engine/numerics/linalg'
import { logit } from 'omai-engine/numerics/special'
import { keyFromPath } from 'omai-engine/random'
import { clip, matmul, take, tensor, toArray, toFlat, transpose } from 'omai-engine/tensor'

export type DatasetKey = 'moons' | 'blobs' | 'circles' | 'xor' | 'spirals' | 'anisotropic' | 'checkerboard'
export type Rows = number[][]

/** A dataset's knobs: noise sd (moons, circles, spirals; the blob sd of XOR), separation, inner radius, turns, tiles. */
export type DataKnobs = Readonly<Partial<Record<'noise' | 'separation' | 'factor' | 'turns' | 'tiles', number>>>

/** A dataset and, when known, the Bayes classifier's log-odds of class 1 and the Bayes error rate. */
export interface ClassifierData {
  readonly x: Rows
  readonly y: number[]
  readonly truth: { readonly score: (rows: Rows) => number[]; readonly bayesError: number } | null
}

const EPS = 1e-12

/** The generator and generator knobs of each dataset. */
function source(
  dataset: DatasetKey,
  k: DataKnobs,
): { gen: DatasetGenerator<ClassificationData>; knobs: Record<string, number | string> } {
  switch (dataset) {
    case 'moons':
      return { gen: moons, knobs: { noise: k.noise ?? 0.25, spacing: 'random' } }
    case 'blobs':
      return { gen: blobs, knobs: { centers: 2, clusterStd: 1, layout: 'polygon', separation: k.separation ?? 2 } }
    case 'circles':
      return { gen: circles, knobs: { noise: k.noise ?? 0.12, factor: k.factor ?? 0.5 } }
    case 'xor':
      return { gen: xor, knobs: { noise: k.noise ?? 0.45 } }
    case 'spirals':
      return { gen: spirals, knobs: { noise: k.noise ?? 0.05, arms: 2, turns: k.turns ?? 1 } }
    case 'anisotropic':
      return { gen: blobs, knobs: { centers: 2, clusterStd: 1, layout: 'polygon', separation: k.separation ?? 2.5 } }
    case 'checkerboard':
      return { gen: checkerboard, knobs: { cells: k.tiles ?? 3 } }
  }
}

/** The anisotropic set's map A = R(θ) S(k) D(s): stretch x₁ by s, shear x₁ += k x₂, rotate by θ. */
function anisotropicMatrix(rotation = -Math.PI / 4, shear = 1, stretch = 0.6): Rows {
  const [c, s] = [Math.cos(rotation), Math.sin(rotation)]
  const rs = [
    [c, -s],
    [s, c],
  ]
  const sh = [
    [1, shear],
    [0, 1],
  ]
  return toArray(
    matmul(matmul(rs, sh), [
      [stretch, 0],
      [0, 1],
    ]),
  ) as Rows
}

/**
 * One dataset of exactly `n` rows with class-1 prevalence `prevalence`.
 *
 * @param dataset - Which generator.
 * @param n - Rows.
 * @param prevalence - Share of class 1.
 * @param knobs - The dataset's knobs.
 * @returns Rows, labels and the Bayes truth.
 */
export function classifierData(dataset: DatasetKey, n: number, prevalence: number, knobs: DataKnobs): ClassifierData {
  const { gen, knobs: genKnobs } = source(dataset, knobs)
  // Enough rows that both classes can supply their share (the checkerboard's classes can be 5 : 4 cells).
  const nGen = Math.ceil(2.5 * n * Math.max(prevalence, 1 - prevalence))
  const made = generate(gen, { knobs: { ...genKnobs, n: nGen }, key: keyFromPath(1, 'classifier-data', dataset) })
  const g = withPrevalence(made, { prevalence, n, key: keyFromPath(1, 'classifier-data', dataset, 'prevalence') })
  const raw = toArray(g.data.x) as Rows
  const y = Array.from(toFlat(g.data.y))
  const posterior = g.truth.posterior
  const a = dataset === 'anisotropic' ? anisotropicMatrix() : null
  // Rows map as x' = A x, so a row vector is r' = r Aᵀ and back r = r' A⁻ᵀ.
  const x = a ? (toArray(matmul(raw, transpose(a))) as Rows) : raw
  const back = a ? transpose(inv(a)) : null
  const bayesError = g.truth.bayesError
  if (posterior === undefined || typeof bayesError !== 'number') return { x, y, truth: null }
  const score = (rows: Rows): number[] => {
    const at = back ? matmul(rows, back) : tensor(rows)
    return Array.from(toFlat(logit(clip(take(posterior(at), [1], 1), EPS, 1 - EPS))))
  }
  return { x, y, truth: { score, bayesError } }
}
