/**
 * The MAP GPLVM (Lawrence, 2005) composed from omai-engine calls, for the font-manifold specimen: each of the D outputs
 * of the data Y (N × D) is an independent GP over latent points X (N × Q) with a shared kernel, so with
 * K = k(X, X) + σ² I the log likelihood is −D/2 log|K| − ½ tr(K⁻¹ Y Yᵀ) − ND/2 log 2π. The MAP fit adds the
 * standard-normal prior on X and runs L-BFGS (omai lbfgsAlgorithm, gradients by autodiff through the Cholesky factor)
 * jointly over X and the log hyperparameters. The data enter only through M with M Mᵀ = Y Yᵀ (dual PCA by eigh), so an
 * evaluation costs O(N³) whatever D is, and X starts at the PCA scores. A port of aifn's gplvmProblem / gplvmFitSteps
 * / gplvmModel, which omai-engine does not have.
 */

import { type Kernel, scaleKernel, withTheta } from 'omai-engine/kernels'
import { cholesky, eigh, solveTriangular } from 'omai-engine/numerics/linalg'
import { lbfgsAlgorithm, type LbfgsState } from 'omai-engine/optim'
import {
  add,
  diagonal,
  exp,
  eye,
  fromStorage,
  log,
  matmul,
  mul,
  reshape,
  slice,
  square,
  sum,
  tensor,
  toFlat,
  transpose,
  type Tensor,
  type Value,
} from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

const LOG_2PI = Math.log(2 * Math.PI)

/** Options of the fitting problem. */
export type GplvmOptions = {
  /** The stationary base kernel (its one hyperparameter the length scale); scaled by σ_f². */
  readonly kernel: Kernel
  /** Latent dimensions Q (default 2). */
  readonly latentDim?: number
  /** Starting noise variance σ² (default 0.1), above the floor. */
  readonly noiseVariance?: number
  /** Least noise variance, σ² = floor + e^u (default 1e-4): with D ≫ N the likelihood alone drives σ² to 0. */
  readonly noiseFloor?: number
}

/** The fitting problem: the centred, standardised data, their factor M, the PCA start and the objective. */
export type GplvmProblem = {
  readonly n: number
  readonly d: number
  readonly q: number
  /** Column means subtracted from Y, [D]. */
  readonly mean: Float64Array
  /** The overall sd the centred data were divided by. */
  readonly scale: number
  /** The centred, scaled data, N × D. */
  readonly y: Tensor
  /** M with M Mᵀ = Y Yᵀ, N × r. */
  readonly m: Tensor
  /** σ_f² · base kernel, with log hyperparameters [log ℓ, log σ_f²]. */
  readonly template: Kernel
  readonly noiseFloor: number
  /** θ = (vec X row-major, log ℓ, log σ_f², log(σ² − floor)) at the PCA start. */
  readonly theta0: Float64Array
  /** The negative log posterior at θ, differentiable. */
  readonly negLogPosterior: (theta: Value) => Value
}

/** θ split into the latent points and the kernel and noise parts. */
function parts(theta: Value, n: number, q: number) {
  const x = reshape(slice(theta, [0], [n * q]), [n, q])
  const logs = slice(theta, [n * q], [n * q + 2])
  const u = slice(theta, [n * q + 2], [n * q + 3])
  return { x, logs, u }
}

/**
 * Build the problem: centre and standardise the data, factor Y Yᵀ by eigh (dual PCA), and start the latent points at
 * the PCA scores scaled so that the first has unit sd.
 */
export function gplvmProblem(data: Tensor, options: GplvmOptions): GplvmProblem {
  const [n, d] = data.shape as [number, number]
  const q = options.latentDim ?? 2
  const floor = options.noiseFloor ?? 1e-4
  const raw = toFlat(data)
  const mean = new Float64Array(d)
  for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) mean[j] += raw[i * d + j] / n
  const centred = new Float64Array(n * d)
  let ss = 0
  for (let i = 0; i < n; i++)
    for (let j = 0; j < d; j++) {
      const v = raw[i * d + j] - mean[j]
      centred[i * d + j] = v
      ss += v * v
    }
  const scale = Math.sqrt(ss / (n * d)) || 1
  const y = fromStorage(
    centred.map((v) => v / scale),
    [n, d],
    'float64',
  )
  const { eigenvalues, eigenvectors } = eigh(matmul(y, transpose(y)), { symmetrise: true })
  const lam = Array.from(toFlat(eigenvalues))
  const vec = toFlat(eigenvectors)
  // Largest first; keep the numerical rank (at least Q).
  const order = lam.map((_, i) => i).sort((a, b) => lam[b] - lam[a])
  const top = lam[order[0]]
  const keep = order.filter((i, k) => k < q || lam[i] > 1e-10 * top)
  const r = keep.length
  const m = new Float64Array(n * r)
  keep.forEach((c, k) => {
    const s = Math.sqrt(Math.max(lam[c], 0))
    for (let i = 0; i < n; i++) m[i * r + k] = vec[i * n + c] * s
  })
  // PCA scores: the first Q columns of M, scaled so the first has unit sd.
  let sd0 = 0
  for (let i = 0; i < n; i++) sd0 += m[i * r] ** 2 / n
  const unit = 1 / Math.sqrt(sd0 || 1)
  const theta0 = new Float64Array(n * q + 3)
  for (let i = 0; i < n; i++) for (let k = 0; k < q; k++) theta0[i * q + k] = m[i * r + k] * unit
  theta0[n * q] = 0
  theta0[n * q + 1] = 0
  theta0[n * q + 2] = Math.log((options.noiseVariance ?? 0.1) - floor)
  const mT = fromStorage(m, [n, r], 'float64')
  const template = scaleKernel(options.kernel, 1)
  const negLogPosterior = (theta: Value): Value => {
    const { x, logs, u } = parts(theta, n, q)
    const kernel = withTheta(template, logs)
    const noise = add(exp(u), floor)
    const k = add(kernel.k(x), mul(noise, eye(n)))
    const l = cholesky(k)
    const a = solveTriangular(l, mT, { lower: true })
    // D/2 log|K| + ½ ‖L⁻¹ M‖² + ND/2 log 2π, plus the prior ½ ‖X‖² + NQ/2 log 2π.
    const logDet = sum(log(diagonal(l)))
    const lik = add(add(mul(logDet, d), mul(sum(square(a)), 0.5)), (n * d * LOG_2PI) / 2)
    return add(lik, add(mul(sum(square(x)), 0.5), (n * q * LOG_2PI) / 2))
  }
  return { n, d, q, mean, scale, y, m: mT, template, noiseFloor: floor, theta0, negLogPosterior }
}

/** One state of the fit, as the figure plays it. */
export type GplvmState = {
  /** θ at this step. */
  readonly x: Float64Array
  /** The log posterior (minus the optimiser's value). */
  readonly logPosterior: number
  /** The optimiser's verdict on the last state ('converged', ...), absent while running. */
  readonly status?: string
}

/** The MAP fit as a lazy stream of L-BFGS states from PCA (state 0), up to maxSteps steps. */
export function* gplvmFit(problem: GplvmProblem, maxSteps: number): Generator<GplvmState> {
  const algorithm = lbfgsAlgorithm(problem.negLogPosterior, problem.theta0)
  for (const s of iterate<LbfgsState>(algorithm, { maxSteps }))
    yield { x: Float64Array.from(s.state.x), logPosterior: -s.state.value, ...(s.status ? { status: s.status } : {}) }
}

/** The fitted GPLVM at a state: its latent points, hyperparameters and the map from latent points to data. */
export type GplvmModel = {
  /** Latent points, row-major N × Q. */
  readonly latent: Float64Array
  readonly lengthScale: number
  /** σ_f², in the standardised data's units. */
  readonly signalVariance: number
  /** σ², in the standardised data's units. */
  readonly noiseVariance: number
  /** The posterior mean of the data at latent points (rows of Q numbers), in the data's units: one row per point. */
  project(points: readonly (readonly number[])[]): Float64Array[]
  /** The posterior sd of every output at latent points, as a fraction of σ_f (0 at the data, 1 far from them). */
  sdRatio(points: readonly (readonly number[])[]): Float64Array
}

/** The model at θ: K factored once; the solve against Y is made on the first projection. */
export function gplvmModel(problem: GplvmProblem, theta: Float64Array): GplvmModel {
  const { n, q, d } = problem
  const latent = theta.slice(0, n * q)
  const x = fromStorage(latent.slice(), [n, q], 'float64')
  const logs = theta.slice(n * q, n * q + 2)
  const kernel = withTheta(problem.template, Array.from(logs))
  const noise = problem.noiseFloor + Math.exp(theta[n * q + 2])
  const l = cholesky(add(kernel.k(x), mul(noise, eye(n))))
  let alpha: Value | null = null
  const solveY = () => {
    alpha ??= solveTriangular(l, solveTriangular(l, problem.y, { lower: true }), { lower: true, transpose: true })
    return alpha
  }
  const signal = Math.exp(logs[1])
  return {
    latent,
    lengthScale: Math.exp(logs[0]),
    signalVariance: signal,
    noiseVariance: noise,
    project(points) {
      if (points.length === 0) return []
      const ks = kernel.k(tensor(points.map((p) => [...p])), x)
      const f = toFlat(matmul(ks, solveY()))
      return points.map((_, i) => {
        const row = new Float64Array(d)
        for (let j = 0; j < d; j++) row[j] = f[i * d + j] * problem.scale + problem.mean[j]
        return row
      })
    },
    sdRatio(points) {
      if (points.length === 0) return new Float64Array(0)
      const at = tensor(points.map((p) => [...p]))
      const v = solveTriangular(l, kernel.k(x, at), { lower: true })
      const reduced = toFlat(sum(square(v), 0))
      const prior = toFlat(kernel.diag(at))
      return Float64Array.from(prior, (p, i) => Math.sqrt(Math.max(p - reduced[i], 0) / signal))
    },
  }
}
