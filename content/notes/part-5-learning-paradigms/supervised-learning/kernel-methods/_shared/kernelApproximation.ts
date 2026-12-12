/**
 * The kernel approximation study of the kernel-approximation note, composed from engine calls: a one-dimensional sinc
 * sample whose inputs crowd into one region, exact kernel ridge regression (`kernelRidge`), and ridge regression on
 * three explicit feature maps of the same RBF kernel: Nyström with uniformly drawn landmarks (`nystroem`), Nyström with
 * landmarks drawn by ridge leverage score, and random Fourier features (`randomFourierFeatures`), each fitted with
 * `featureRidge`.
 */
import { featureRidge, hatDiagonal, kernelRidge } from 'omai-engine/kernel-methods'
import { approximateGram, type FeatureMap, gram, nystroem, randomFourierFeatures, rbfKernel } from 'omai-engine/kernels'
import { choice, Generator, type Key, keyFromPath } from 'omai-engine/random'
import { item, linspace, square, sub, sum, toFlat, type TensorLike } from 'omai-engine/tensor'

export const RANGE: [number, number] = [-5, 5]
/** The dense region of the inputs: a share of the points falls uniformly here, the rest on the remainder of RANGE. */
export const DENSE: [number, number] = [-5, -1]
export const GRID = toFlat(linspace(RANGE[0], RANGE[1], 201))
/** The feature counts of the sweep. */
export const SIZES = [4, 8, 16, 32, 64, 128]
/** Independent draws of each map per feature count in the sweep. */
export const DRAWS = 3

export type Method = 'uniform' | 'leverage' | 'fourier'
export const METHODS: Method[] = ['uniform', 'leverage', 'fourier']
export const METHOD_LABELS: Record<Method, string> = {
  uniform: 'Nyström, uniform landmarks',
  leverage: 'Nyström, leverage-score landmarks',
  fourier: 'random Fourier features',
}

/** The settings of the data and the kernel ridge problem. */
export interface Problem {
  readonly n: number
  /** The share of the inputs in the dense region, in [0, 1]. */
  readonly share: number
  readonly noise: number
  readonly seed: number
  readonly lengthScale: number
  /** The ridge penalty λ of (K + λI)⁻¹y. */
  readonly lambda: number
}

const sinc = (x: number) => (Math.abs(x) < 1e-12 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x))

/** n inputs, a share of them uniform on DENSE and the rest uniform on the remainder of RANGE, and y = sinc(x) + noise. */
export function sample(n: number, share: number, noise: number, key: Key) {
  const g = new Generator(key)
  const u = toFlat(g.uniform([n]))
  const v = toFlat(g.uniform([n]))
  const e = toFlat(g.normal([n]))
  const x = u.map((a, i) =>
    v[i] < share ? DENSE[0] + (DENSE[1] - DENSE[0]) * a : DENSE[1] + (RANGE[1] - DENSE[1]) * a,
  )
  return { x, rows: x.map((a) => [a]), y: x.map((a, i) => sinc(a) + noise * e[i]), truth: x.map(sinc) }
}

/** The training and test samples of a problem (the test inputs follow the training distribution, without noise). */
export function problemData(p: Problem) {
  return {
    train: sample(p.n, p.share, p.noise, keyFromPath(0, p.seed, 1)),
    test: sample(500, p.share, 0, keyFromPath(0, p.seed, 2)),
  }
}

/**
 * Landmark rows drawn without replacement with probability proportional to the ridge leverage scores
 * ℓᵢ(λ) = [K(K + λI)⁻¹]ᵢᵢ, the diagonal of the kernel ridge smoother (`hatDiagonal`). Stands in for a missing
 * leverage-score sampling option of the engine's `nystroem` (OMAI_ENGINE_GAPS.md, kernel-methods-1). Exact scores need
 * the O(n³) inverse that the approximation is meant to avoid; Musco and Musco's recursive sampling estimates them in
 * O(n m²).
 */
export function leverageLandmarks(scores: readonly number[], m: number, key: Key): number[] {
  return Array.from(choice(key, scores.length, m, { replace: false, weights: [...scores] }).data)
}

/** One feature map of the kernel with m features. */
export function featureMap(
  method: Method,
  lengthScale: number,
  rows: number[][],
  m: number,
  scores: readonly number[],
  key: Key,
): { map: FeatureMap; landmarks: number[] } {
  const kernel = rbfKernel({ lengthScale })
  if (method === 'fourier') {
    return { map: randomFourierFeatures({ inputDim: 1, nComponents: m, kernel, key }), landmarks: [] }
  }
  const indices = method === 'leverage' ? leverageLandmarks(scores, m, key) : undefined
  const ny = nystroem(kernel, rows, indices ? { indices } : { nComponents: m, key })
  return { map: ny, landmarks: [...ny.componentIndices] }
}

const rms = (a: readonly number[], b: readonly number[]) =>
  Math.sqrt(a.reduce((s, v, i) => s + (v - b[i]) ** 2, 0) / a.length)

/** ‖K − K̃‖_F / ‖K‖_F. */
function relativeError(exact: TensorLike, approx: TensorLike, norm: number): number {
  return Math.sqrt(item(sum(square(sub(exact, approx))))) / norm
}

/** The exact fit of a problem and what every approximation needs from it. */
export function exactFit(p: Problem) {
  const data = problemData(p)
  const kernel = rbfKernel({ lengthScale: p.lengthScale })
  const K = gram(kernel, data.train.rows)
  const model = kernelRidge.with({ kernel, alpha: p.lambda }).fit({ x: data.train.rows, y: data.train.y })
  return {
    data,
    K,
    scores: toFlat(hatDiagonal(K, p.lambda)),
    grid: toFlat(model.predict(GRID.map((v) => [v]))),
    rmse: rms(toFlat(model.predict(data.test.rows)), data.test.truth),
  }
}

/** One approximate fit: its curve on GRID, its landmarks, its test error and its Gram error. */
export function approximateFit(
  p: Problem,
  exact: ReturnType<typeof exactFit>,
  method: Method,
  m: number,
  draw: number,
) {
  const { train, test } = exact.data
  const { map, landmarks } = featureMap(
    method,
    p.lengthScale,
    train.rows,
    Math.min(m, train.rows.length),
    exact.scores,
    keyFromPath(0, p.seed, 3, METHODS.indexOf(method), m, draw),
  )
  const fit = featureRidge(map, train.rows, train.y, p.lambda)
  const norm = Math.sqrt(item(sum(square(exact.K))))
  return {
    grid: toFlat(fit.predict(GRID.map((v) => [v]))),
    landmarks: landmarks.map((i) => train.x[i]),
    rmse: rms(toFlat(fit.predict(test.rows)), test.truth),
    gramError: relativeError(exact.K, approximateGram(map, train.rows), norm),
  }
}

/** The sweep: mean Gram error and mean test RMSE over DRAWS draws, per method and feature count. */
export interface Sweep {
  readonly sizes: number[]
  readonly gramError: Record<Method, number[]>
  readonly rmse: Record<Method, number[]>
  readonly exactRmse: number
}

export function sweep(p: Problem, progress: (fraction: number) => void = () => {}): Sweep {
  const exact = exactFit(p)
  const gramError = { uniform: [], leverage: [], fourier: [] } as Record<Method, number[]>
  const rmse = { uniform: [], leverage: [], fourier: [] } as Record<Method, number[]>
  let done = 0
  for (const method of METHODS) {
    for (const m of SIZES) {
      let g = 0
      let r = 0
      for (let d = 0; d < DRAWS; d++) {
        const a = approximateFit(p, exact, method, m, d)
        g += a.gramError / DRAWS
        r += a.rmse / DRAWS
      }
      gramError[method].push(g)
      rmse[method].push(r)
      progress(++done / (METHODS.length * SIZES.length))
    }
  }
  return { sizes: SIZES, gramError, rmse, exactRmse: exact.rmse }
}
