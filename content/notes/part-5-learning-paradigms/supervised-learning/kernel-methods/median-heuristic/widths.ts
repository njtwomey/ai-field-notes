/**
 * The median-heuristic experiment of the figure, as a pure function so it can be checked outside the page: one of the
 * engine's synthetic data sets, distances over random pairs, three candidate RBF widths from their quantiles, and the
 * five-fold cross-validated accuracy of the engine's SVM at each candidate and along a grid of widths.
 */
import { generate } from 'omai-engine/data'
import { checkerboard, circles, moons, spirals, xor } from 'omai-engine/datasets'
import { rbfKernel } from 'omai-engine/kernels'
import { crossValidate, stratifiedKFold } from 'omai-engine/learn/model-selection'
import { Generator, keyFromPath } from 'omai-engine/random'
import { histogram, quantile } from 'omai-engine/stats'
import { svc } from 'omai-engine/svm'
import { item, linspace, std, toArray, toFlat } from 'omai-engine/tensor'

export type DataName = 'moons' | 'circles' | 'xor' | 'spirals' | 'checkerboard'
export const DATA: { value: DataName; label: string }[] = [
  { value: 'moons', label: 'two moons' },
  { value: 'circles', label: 'two circles' },
  { value: 'xor', label: 'xor' },
  { value: 'spirals', label: 'two spirals' },
  { value: 'checkerboard', label: 'checkerboard' },
]
export const QUANTILES = [0.1, 0.5, 0.9] as const
export const NAMES = ['0.1 quantile', 'median', '0.9 quantile']
export const PAIRS = 1000
export const FOLDS = 5
export const GRID = toFlat(linspace(-1.5, 1, 13)).map((v) => 10 ** v)

/** One of the engine's synthetic two-class data sets, with the noise level applied where the generator has one. */
function makeData(name: DataName, n: number, noise: number, seed: number) {
  const key = keyFromPath(0, seed, 'data')
  if (name === 'moons') return generate(moons, { knobs: { n, noise }, key }).data
  if (name === 'circles') return generate(circles, { knobs: { n, noise, factor: 0.5 }, key }).data
  // Four Gaussian blobs at (±1, ±1).
  if (name === 'xor') return generate(xor, { knobs: { n, separation: 1, noise: 0.2 + noise }, key }).data
  // omai's spirals need a noise of at least 0.005.
  if (name === 'spirals') return generate(spirals, { knobs: { n, noise: Math.max(noise, 0.005) }, key }).data
  return generate(checkerboard, { knobs: { n, cells: 4 }, key }).data
}

export const BINS = 30

export type Params = { data: DataName; n: number; noise: number; C: number; seed: number }

/** Everything the figure draws, for one setting of its controls. */
export function experiment(p: Params) {
  const d = makeData(p.data, p.n, p.noise, p.seed)
  const X = toArray(d.x) as number[][]
  const y = toFlat(d.y)
  const train = { x: X, y }
  const n = X.length

  // Distances between random pairs of distinct points.
  const ia = toFlat(new Generator(keyFromPath(0, p.seed, 'pair-a')).integers(0, n, [PAIRS]))
  const ib = toFlat(new Generator(keyFromPath(0, p.seed, 'pair-b')).integers(0, n, [PAIRS]))
  const dist = ia
    .map((a, k) => (a === ib[k] ? NaN : Math.hypot(X[a][0] - X[ib[k]][0], X[a][1] - X[ib[k]][1])))
    .filter((v) => !Number.isNaN(v))
  const q = QUANTILES.map((p) => quantile(dist, p))

  // exp(−λ²r²) with λ = 1/d is the RBF exp(−r²/2ℓ²) with lengthscale ℓ = d/√2.
  // The kernel is passed as an object: svc's named 'rbf' keeps γ within [10⁻³, 10], and the grid reaches γ = 500.
  const machine = (ell: number) => svc.with({ C: p.C, kernel: rbfKernel({ lengthScale: ell }) })
  const fit = (ell: number) =>
    crossValidate(machine(ell), train, {
      cv: stratifiedKFold(FOLDS, { shuffle: true }),
      scoring: 'accuracy',
      key: keyFromPath(0, p.seed, 'cv'),
    })
  const candidates = q.map((v) => {
    const cv = fit(v / Math.SQRT2)
    // The sample standard deviation over the folds (omai's cv.std is the population one).
    return {
      lengthscale: v / Math.SQRT2,
      accuracy: cv.mean.accuracy,
      std: item(std([...cv.testScores.accuracy], undefined, { ddof: 1 })),
    }
  })
  const grid = GRID.map((ell) => fit(ell).mean.accuracy)
  const best = candidates.reduce((b, c, i) => (c.accuracy > candidates[b].accuracy ? i : b), 0)

  // The decision function of each candidate, fitted on all the data, on a grid around it.
  const lo = [0, 1].map((j) => Math.min(...X.map((p) => p[j])))
  const hi = [0, 1].map((j) => Math.max(...X.map((p) => p[j])))
  const pad = 0.1 * Math.max(hi[0] - lo[0], hi[1] - lo[1])
  const gx = toFlat(linspace(lo[0] - pad, hi[0] + pad, 41))
  const gy = toFlat(linspace(lo[1] - pad, hi[1] + pad, 41))
  const at = gy.flatMap((b) => gx.map((a) => [a, b]))
  const fields = candidates.map((c) => {
    const model = machine(c.lengthscale).fit(train)
    // The decision function of two classes: positive favours class 1.
    const f = toFlat(model.decisionFunction(at))
    return gy.map((_, r) => f.slice(r * gx.length, (r + 1) * gx.length))
  })
  const histTop = Math.max(...toFlat(histogram(dist, { bins: BINS }).counts))
  return { X, y, dist, histTop, q, candidates, grid, best, gx, gy, fields }
}
