/**
 * The data and fits behind the SpiralRegression figure: points along a spiral in the plane whose target is their
 * position along the curve, a few labelled points spread along it, and kernel ridge regression against Laplacian
 * regularised least squares on a nearest-neighbour graph of all points.
 */
import { crossGram, gram, rbfKernel } from 'omai-engine/kernels'
import { laplacianRlsAlgorithm } from 'omai-engine/learn'
import { rootMeanSquaredError } from 'omai-engine/metrics'
import { Generator, keyFromPath } from 'omai-engine/random'
import { matmul, tensor, toArray, toFlat, type Tensor } from 'omai-engine/tensor'
import { runAlgorithm } from 'omai-engine/trace'

export const POINTS = 150
export const T_RANGE: [number, number] = [Math.PI, 4 * Math.PI]
const NOISE = 0.04
const GRAPH_SIGMA = 0.15

/** Arc length of the spiral r = t/4 from t = 0 to t. */
const arc = (t: number) => 0.125 * (t * Math.sqrt(t * t + 1) + Math.asinh(t))

/** The point of the spiral at parameter t. */
export const spiralPoint = (t: number): [number, number] => [0.25 * t * Math.cos(t), 0.25 * t * Math.sin(t)]

/** The target at parameter t: the arc-length position along the spiral, scaled to [−1, 1]. */
export function target(t: number): number {
  const a = arc(T_RANGE[0])
  const b = arc(T_RANGE[1])
  return (2 * (arc(t) - a)) / (b - a) - 1
}

/** Points on the spiral (sorted by t) with small noise, and their targets. */
export function spiralData(seed: number) {
  const t = toFlat(new Generator(keyFromPath(0, seed, 't')).uniform([POINTS], T_RANGE[0], T_RANGE[1])).sort(
    (a, b) => a - b,
  )
  const z = toArray(new Generator(keyFromPath(0, seed, 'noise')).normal([POINTS, 2])) as number[][]
  const xy = t.map((v, i) => {
    const [a, b] = spiralPoint(v)
    return [a + NOISE * z[i][0], b + NOISE * z[i][1]]
  })
  return { t, xy, x: tensor(xy), y: t.map(target) }
}

/** `count` labelled points spread evenly along the curve (by rank in t). */
export function spreadLabels(count: number): number[] {
  return Array.from({ length: count }, (_, q) =>
    Math.round((0.03 + (0.94 * q) / Math.max(1, count - 1)) * (POINTS - 1)),
  )
}

/**
 * LapRLS (γ_I > 0) or kernel ridge regression (γ_I = 0) fitted values at the training points and at extra points. The
 * graph is the k-nearest-neighbour graph of all points with heat weights exp(−‖xᵢ − xⱼ‖² / 2σ²).
 */
export function fitSpiral(
  data: ReturnType<typeof spiralData>,
  k: number,
  labelled: readonly number[],
  options: { lengthscale: number; gammaA: number; gammaI: number; extra?: Tensor },
) {
  const kernel = rbfKernel({ lengthScale: options.lengthscale })
  const isLabelled = new Set(labelled)
  const algorithm = laplacianRlsAlgorithm(
    { x: data.x, y: data.y.map((v, i) => (isLabelled.has(i) ? v : Number.NaN)) },
    {
      kernel: 'rbf',
      gamma: 1 / (2 * options.lengthscale ** 2),
      degree: 3,
      coef0: 1,
      gammaA: options.gammaA,
      gammaI: options.gammaI,
      nNeighbors: k,
      graphGamma: 1 / (2 * GRAPH_SIGMA ** 2),
      normalised: false,
    },
    'regression',
  )
  const alpha = tensor(runAlgorithm(algorithm, { maxSteps: 1 }).state.alpha)
  const fitted = toFlat(matmul(gram(kernel, data.x), alpha))
  const extra = options.extra ? toFlat(matmul(crossGram(kernel, options.extra, data.x), alpha)) : []
  const unlabelled = data.y.map((_, i) => i).filter((i) => !isLabelled.has(i))
  const rmse = rootMeanSquaredError(
    unlabelled.map((i) => data.y[i]),
    unlabelled.map((i) => fitted[i]),
  ).estimate.value
  return { fitted, extra, rmse }
}
