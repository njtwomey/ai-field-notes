/**
 * The periodic heat equation u_t = D u_xx on [0, 1) as an operator-learning problem, composed from engine calls for the
 * operator-learning figures: inputs drawn from a periodic Gaussian prior as Fourier series, their exact solutions,
 * and three closed-form linear operator fits (a ridge map on grid values, one complex multiplier per Fourier mode, and
 * a physics-informed space-time multiplier fitted from the equation's residual).
 */
import { irfft, rfft } from 'omai-engine/numerics/fourier'
import { solve, solveTridiagonal } from 'omai-engine/numerics/linalg'
import { type Key, normal } from 'omai-engine/random'
import { add, eye, fromStorage, matmul, mul, type Tensor, toFlat, transpose } from 'omai-engine/tensor'

/** A real periodic function on [0, 1): f(x) = a₀ + Σₖ (aₖ cos 2πkx + bₖ sin 2πkx), k = 1..K. */
export type FourierSeries1d = { mean: number; cos: number[]; sin: number[] }

/** The periodic prior N(0, σ²(−Δ + τ²I)^(−α)) over Fourier coefficients. */
export type PeriodicPrior = {
  /** The inverse length scale τ (default 5). */
  tau?: number
  /** The smoothness exponent α > 1/2 (default 2). */
  alpha?: number
  /** The scale σ (default τ^α, so the mean has variance 1). */
  sigma?: number
  /** The number of Fourier modes K kept (default 32). */
  modes?: number
}

/** The variance of the coefficient of cos 2πkx (and sin 2πkx), k ≥ 1: 2σ²((2πk)² + τ²)^(−α). */
function priorVariance(k: number, prior: PeriodicPrior): number {
  const tau = prior.tau ?? 5
  const alpha = prior.alpha ?? 2
  const sigma = prior.sigma ?? tau ** alpha
  return 2 * sigma ** 2 * ((2 * Math.PI * k) ** 2 + tau ** 2) ** -alpha
}

/** `count` zero-mean functions drawn from the periodic prior: per function K cosine then K sine coefficients. */
export function periodicGaussianField(key: Key, count: number, prior: PeriodicPrior = {}): FourierSeries1d[] {
  const K = prior.modes ?? 32
  const z = toFlat(normal(key, [count, 2 * K]))
  const sd = Array.from({ length: K }, (_, k) => Math.sqrt(priorVariance(k + 1, prior)))
  return Array.from({ length: count }, (_, i) => ({
    mean: 0,
    cos: sd.map((s, k) => s * z[i * 2 * K + k]),
    sin: sd.map((s, k) => s * z[i * 2 * K + K + k]),
  }))
}

/** The exact solution at time t of the periodic heat equation from f: mode k decays by exp(−D(2πk)²t). */
export function heatSeriesSolution(f: FourierSeries1d, diffusivity: number, time: number): FourierSeries1d {
  const decay = (k: number) => Math.exp(-diffusivity * (2 * Math.PI * k) ** 2 * time)
  return { mean: f.mean, cos: f.cos.map((c, k) => c * decay(k + 1)), sin: f.sin.map((c, k) => c * decay(k + 1)) }
}

/** The uniform periodic grid x_j = j/n on [0, 1). */
export const periodicGrid = (n: number): number[] => Array.from({ length: n }, (_, j) => j / n)

/**
 * A series on the uniform periodic grid of n points (n > 2K), by the inverse real FFT of its half spectrum:
 * X₀ = n a₀ and Xₖ = (n/2)(aₖ − i bₖ).
 */
export function evaluateSeries(f: FourierSeries1d, n: number): number[] {
  const H = Math.floor(n / 2) + 1
  const re = new Float64Array(H)
  const im = new Float64Array(H)
  re[0] = n * f.mean
  for (let k = 0; k < f.cos.length && k + 1 < H; k++) {
    re[k + 1] = (n / 2) * f.cos[k]
    im[k + 1] = -(n / 2) * f.sin[k]
  }
  return toFlat(irfft({ re: Array.from(re), im: Array.from(im) }, n))
}

/** Solved pairs of the heat equation on an n-point grid, rows of `inputs` and `outputs` [count, n]. */
export function heatOperatorPairs(
  key: Key,
  options: { count: number; grid: number; diffusivity: number; time: number; prior?: PeriodicPrior },
): { x: number[]; inputs: Tensor; outputs: Tensor } {
  const { count, grid, diffusivity, time, prior = {} } = options
  const series = periodicGaussianField(key, count, prior)
  const inputs = series.flatMap((f) => evaluateSeries(f, grid))
  const outputs = series.flatMap((f) => evaluateSeries(heatSeriesSolution(f, diffusivity, time), grid))
  return {
    x: periodicGrid(grid),
    inputs: fromStorage(Float64Array.from(inputs), [count, grid], 'float64'),
    outputs: fromStorage(Float64Array.from(outputs), [count, grid], 'float64'),
  }
}

/**
 * The ridge map on grid values: G minimising Σᵢ ‖aᵢG − uᵢ‖² + ridge ‖G‖²_F, by the normal equations
 * (AᵀA + ridge I) G = AᵀB. Predict with matmul(inputs, G).
 */
export function fitDenseOperator(inputs: Tensor, outputs: Tensor, ridge = 1e-8): Tensor {
  const n = inputs.shape[1] ?? 0
  const At = transpose(inputs)
  return solve(add(matmul(At, inputs), mul(ridge, eye(n))), matmul(At, outputs)) as Tensor
}

/** A complex multiplier per Fourier mode k = 0..H − 1 of a periodic grid. */
export type FourierMultiplier = { re: number[]; im: number[] }

/**
 * The least-squares Fourier multiplier: per mode k, mₖ = Σᵢ conj(Aᵢₖ) Bᵢₖ / (Σᵢ |Aᵢₖ|² + ridge), with A and B the
 * real FFTs of the inputs and outputs [N, n] along the grid.
 */
export function fitFourierMultiplier(inputs: Tensor, outputs: Tensor, ridge = 1e-12): FourierMultiplier {
  const [N = 0, n = 0] = inputs.shape
  const H = Math.floor(n / 2) + 1
  const A = rfft(inputs)
  const B = rfft(outputs)
  const [ar, ai, br, bi] = [toFlat(A.re), toFlat(A.im), toFlat(B.re), toFlat(B.im)]
  const re: number[] = []
  const im: number[] = []
  for (let k = 0; k < H; k++) {
    let numRe = 0
    let numIm = 0
    let den = ridge
    for (let i = 0; i < N; i++) {
      const j = i * H + k
      numRe += ar[j] * br[j] + ai[j] * bi[j]
      numIm += ar[j] * bi[j] - ai[j] * br[j]
      den += ar[j] ** 2 + ai[j] ** 2
    }
    re.push(numRe / den)
    im.push(numIm / den)
  }
  return { re, im }
}

/** A Fourier multiplier applied to functions [N, n] on a periodic grid of any length; uncovered modes are zeroed. */
export function applyFourierMultiplier(m: FourierMultiplier, inputs: Tensor): Tensor {
  const [N = 0, n = 0] = inputs.shape
  const H = Math.floor(n / 2) + 1
  const A = rfft(inputs)
  const [ar, ai] = [toFlat(A.re), toFlat(A.im)]
  const re = new Float64Array(N * H)
  const im = new Float64Array(N * H)
  for (let i = 0; i < N; i++)
    for (let k = 0; k < Math.min(H, m.re.length); k++) {
      const j = i * H + k
      re[j] = m.re[k] * ar[j] - m.im[k] * ai[j]
      im[j] = m.re[k] * ai[j] + m.im[k] * ar[j]
    }
  const half = (v: Float64Array) => fromStorage(v, [N, H], 'float64')
  return irfft({ re: half(re), im: half(im) }, n) as Tensor
}

/** Options of {@link fitPhysicsInformedMultiplier}. */
export type PhysicsInformedMultiplierOptions = {
  /** The solved pairs: inputs and their observed outputs at the final time. */
  train: { input: FourierSeries1d; output: FourierSeries1d }[]
  /** The unsolved inputs on which the residual is evaluated. */
  virtual: FourierSeries1d[]
  diffusivity: number
  time: number
  /** The number of time levels J (Δt = T/J). */
  levels: number
  /** The weight λ of the residual term (0: data only). */
  weight: number
  /** The ridge penalty pulling unidentified multipliers to 0 (default 1e-10). */
  ridge?: number
}

/**
 * The real space-time multiplier mₖ(t_j), j = 1..J, of the periodic heat equation, mode by mode: the data misfit of
 * mₖ(T) on the solved pairs plus λ times the backward-Euler residual (mₖ(t_j) − mₖ(t_{j−1}))/Δt + D(2πk)² mₖ(t_j)
 * weighted by the unsolved inputs' energy in mode k, with mₖ(0) = 1. Each mode's normal equations are tridiagonal
 * (engine `solveTridiagonal`). Returns the final-time multipliers mₖ(T), k = 1..K.
 */
export function fitPhysicsInformedMultiplier(options: PhysicsInformedMultiplierOptions): number[] {
  const { train, virtual, diffusivity, time, levels: J, weight, ridge = 1e-10 } = options
  const K = (train[0]?.input ?? virtual[0]).cos.length
  const dt = time / J
  const final: number[] = []
  for (let k = 0; k < K; k++) {
    let dataEnergy = 0
    let dataCross = 0
    for (const { input, output } of train) {
      dataEnergy += input.cos[k] ** 2 + input.sin[k] ** 2
      dataCross += input.cos[k] * output.cos[k] + input.sin[k] * output.sin[k]
    }
    let virtualEnergy = 0
    for (const v of virtual) virtualEnergy += v.cos[k] ** 2 + v.sin[k] ** 2
    // Residual j is (c m_j − m_{j−1})/Δt, with m_0 = 1.
    const c = 1 + diffusivity * (2 * Math.PI * (k + 1)) ** 2 * dt
    const w = (weight * virtualEnergy) / dt
    const diagonal = Array.from({ length: J }, (_, j) => w * c * c + ridge + (j < J - 1 ? w : 0))
    diagonal[J - 1] += dataEnergy
    const off = Array.from({ length: J - 1 }, () => -w * c)
    const rhs = new Array<number>(J).fill(0)
    rhs[0] += w * c
    rhs[J - 1] += dataCross
    let last = 0
    try {
      const x = J === 1 ? [rhs[0] / diagonal[0]] : toFlat(solveTridiagonal(off, diagonal, off, rhs))
      last = x[J - 1] ?? 0
    } catch {
      // A singular mode (nothing identifies it) keeps the multiplier 0.
    }
    final.push(Number.isFinite(last) ? last : 0)
  }
  return final
}

/** The output series of a final-time multiplier applied to an input series (the mean is carried unchanged). */
export function applyModeMultiplier(final: readonly number[], input: FourierSeries1d): FourierSeries1d {
  return { mean: input.mean, cos: input.cos.map((c, k) => c * final[k]), sin: input.sin.map((s, k) => s * final[k]) }
}
