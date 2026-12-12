/**
 * Figure-specific pieces of the structured and selective state-space notes, composed from omai-engine calls: the HiPPO
 * memory run online over a sampled input and decoded back into its Legendre expansion, the 1-semiseparable mask of
 * Mamba-2 with the multiply counts of its chunked algorithm, Hyena's implicit filter, and the multiply counts of one
 * long causal convolution.
 */

import { discretise } from 'omai-engine/nn'
import { hippoLegS, hippoLegT } from 'omai-engine/nn/blocks'
import { solveTriangular } from 'omai-engine/numerics/linalg'
import { orthovander } from 'omai-engine/numerics/polynomial'
import { Generator, type Key } from 'omai-engine/random'
import { freqresp, impulse, lsim, ss } from 'omai-engine/systems'
import {
  add,
  arange,
  broadcastTo,
  cumsum,
  exp,
  expandDims,
  eye,
  greater,
  greaterEqual,
  log,
  matmul,
  mul,
  reshape,
  sin,
  sub,
  tensor,
  toArray,
  toFlat,
  where,
  type Value,
} from 'omai-engine/tensor'

/** Which history a HiPPO state summarises: the whole past (`legs`) or a sliding window of length θ (`legt`). */
export type HippoMeasure = 'legs' | 'legt'

/**
 * Run the HiPPO system of order N over samples u_1, …, u_T taken every dt, from h_0 = 0, and return every state
 * (row k − 1 is h_k). LegT is time-invariant: discretised once by the bilinear rule and simulated as a discrete
 * state-space system whose output is its next state. LegS is time-varying, h' = (A h + B u)/t, and takes the bilinear
 * step with δ = 1/k at sample k: (I − δA/2) h_k = (I + δA/2) h_{k−1} + δ B u_k, a lower-triangular solve.
 */
export function hippoOnline(
  u: readonly number[],
  dt: number,
  options: { measure: HippoMeasure; order: number; theta: number },
): number[][] {
  const N = options.order
  if (options.measure === 'legt') {
    const { a, b } = hippoLegT(N, { theta: options.theta })
    const d = discretise(a, b, dt, 'bilinear')
    const bb = reshape(d.b, [N, 1])
    // x_{k+1} = Ab x_k + Bb u_k with output y_k = Ab x_k + Bb u_k = h_k.
    const sys = ss(d.a, bb, d.a, bb, { dt })
    return toArray(lsim(sys, tensor([...u])).y) as number[][]
  }
  const { a, b } = hippoLegS(N)
  const I = eye(N)
  const out: number[][] = []
  let h: Value = tensor(new Array<number>(N).fill(0))
  for (let k = 1; k <= u.length; k++) {
    const half = mul(a, 0.5 / k)
    const rhs = add(matmul(add(I, half), h), mul(b, u[k - 1] / k))
    h = solveTriangular(sub(I, half), rhs, { lower: true })
    out.push(toFlat(h))
  }
  return out
}

/** The window [a, b] a state at time t summarises: [0, t] for LegS, [t − θ, t] for LegT. */
export function hippoWindow(measure: HippoMeasure, t: number, theta: number): [number, number] {
  return measure === 'legs' ? [0, t] : [t - theta, t]
}

/**
 * The input decoded from a state at time t, u(x) ≈ Σ_n h_n g_n(x), with g_n(x) = √(2n + 1) P_n(z) the orthonormal
 * Legendre basis on the window mapped to z ∈ [−1, 1].
 */
export function hippoReconstruct(
  state: readonly number[],
  measure: HippoMeasure,
  t: number,
  theta: number,
  xs: readonly number[],
): number[] {
  if (xs.length === 0) return []
  const N = state.length
  const [lo, hi] = hippoWindow(measure, t, theta)
  const z = xs.map((x) => (2 * (x - lo)) / (hi - lo) - 1)
  const scaled = state.map((h, n) => h * Math.sqrt(2 * n + 1))
  return toFlat(matmul(orthovander('legendre', z, N - 1), tensor(scaled)))
}

/**
 * The 1-semiseparable mask of the decays a_1, …, a_T: L_ji = a_{i+1} ⋯ a_j for j ≥ i (1 on the diagonal), 0 above.
 * Built as exp of the masked segment sum of log a (Mamba-2's segsum), so a zero decay cuts the mask to exact zeros.
 */
export function semiseparableMask(a: readonly number[]): number[][] {
  const T = a.length
  const steps = arange(T)
  const j = expandDims(steps, -1)
  const i = expandDims(steps, 0)
  const logs = broadcastTo(expandDims(log(tensor([...a])), -1), [T, T])
  const below = where(greater(j, i), logs, 0)
  return toArray(exp(where(greaterEqual(j, i), cumsum(below, 0), -Infinity))) as number[][]
}

/** Multiply counts of the chunked SSD algorithm with chunk length Q (dense blocks, triangular halves once). */
export type SsdCost = {
  /** Multiplies in the diagonal blocks (the quadratic form inside each chunk). */
  intraChunk: number
  /** Multiplies forming each chunk's final state and reading carried states out. */
  stateProducts: number
  /** Sequential steps of the recurrence between chunks, ⌈T/Q⌉. */
  sequentialSteps: number
}

/** The multiply counts of the chunked SSD algorithm over T positions, state N, P channels and chunks of Q. */
export function ssdCost(T: number, N: number, P: number, Q: number): SsdCost {
  let intraChunk = 0
  let stateProducts = 0
  let sequentialSteps = 0
  for (let start = 0; start < T; start += Q) {
    const q = Math.min(T, start + Q) - start
    intraChunk += ((q * (q + 1)) / 2) * (N + P)
    stateProducts += 2 * q * N * P
    sequentialSteps += 1
  }
  return { intraChunk, stateProducts, sequentialSteps }
}

/** Settings of Hyena's implicit filter. */
export type ImplicitFilterOptions = {
  /** The number of complex exponential features K (the encoding has 2K + 1 columns). */
  features: number
  /** The width of the hidden layers. */
  width: number
  /** The number of hidden layers (each a linear map, then sin(ω ·)). */
  depth: number
  /** The frequency ω of the sine activations. */
  frequency: number
  /** The decay rate α of the window exp(−αt/L). */
  decay: number
  /** The constant b added to the window. */
  bias: number
}

/**
 * One implicit filter of length L (Hyena): an FFN with sine activations applied to the positional encoding
 * [t/L, cos(2πkt/L), sin(2πkt/L)], times the window w(t) = exp(−αt/L) + b. Weights are normal with variance 1/fan-in,
 * biases standard normal, drawn from `key`, so a key fixes the filter.
 */
export function implicitFilter(
  key: Key,
  length: number,
  options: ImplicitFilterOptions,
): { filter: number[]; raw: number[]; window: number[] } {
  const K = options.features
  const t = Array.from({ length }, (_, s) => s)
  const encoding = t.map((s) => [
    s / length,
    ...Array.from({ length: K }, (_, k) => Math.cos((2 * Math.PI * k * s) / length)),
    ...Array.from({ length: K }, (_, k) => Math.sin((2 * Math.PI * k * s) / length)),
  ])
  const g = new Generator(key)
  let h: Value = tensor(encoding)
  let fanIn = 2 * K + 1
  for (let layer = 0; layer < options.depth; layer++) {
    const W = mul(g.normal([fanIn, options.width]), 1 / Math.sqrt(fanIn))
    const b = g.normal([options.width])
    h = sin(mul(add(matmul(h, W), b), options.frequency))
    fanIn = options.width
  }
  const raw = toFlat(matmul(h, mul(g.normal([fanIn]), 1 / Math.sqrt(fanIn))))
  const window = t.map((s) => Math.exp((-options.decay * s) / length) + options.bias)
  return { filter: raw.map((v, s) => v * window[s]), raw, window }
}

/**
 * The multiply counts of one causal convolution of length L, in the long-convolution note's convention: directly
 * L(L + 1)/2 real multiplications; by FFT padded to the power of two M ≥ 2L, three transforms of (M/2) log₂ M complex
 * multiplications plus M pointwise products (complex multiplications counted once each).
 */
export function convolutionMultiplies(length: number): { direct: number; fft: number; padded: number } {
  const M = 2 ** Math.ceil(Math.log2(2 * length))
  return { direct: (length * (length + 1)) / 2, fft: 3 * (M / 2) * Math.log2(M) + M, padded: M }
}

/** A diagonal SSM with one real eigenvalue −α or the conjugate pair −α ± iω, discretised with step Δ. */
export type KernelMode = 'real' | 'complex'

/**
 * One real mode, or one conjugate pair written as the real 2 × 2 rotation form [[−α, −ω], [ω, −α]] with B = (1, 0)
 * and C = (2, 0) (a pair with C = (1, 1) contributes twice the real part of one mode), discretised with step Δ by the
 * zero-order hold or the bilinear rule. The output y_k = C h_k with h_k = Ā h_{k−1} + B̄ u_k is simulated as the
 * discrete system x_{k+1} = Ā x_k + B̄ u_k, y_k = C Ā x_k + C B̄ u_k (x_k = h_{k−1}); its impulse response is the
 * convolution kernel K_k = C Ā^k B̄, and its frequency response is H(e^{iθ}) at θ radians per step.
 */
export function ssmKernel(
  mode: KernelMode,
  alpha: number,
  omega: number,
  delta: number,
  method: 'zoh' | 'bilinear',
  u: readonly number[],
  theta: readonly number[],
): { radius: number; kernel: number[]; recurrent: number[]; response: number[] } {
  const pair = mode === 'complex'
  const A = pair
    ? [
        [-alpha, -omega],
        [omega, -alpha],
      ]
    : [[-alpha]]
  const B = pair ? [[1], [0]] : [[1]]
  const C = pair ? [[2, 0]] : [[1]]
  const d = discretise(A, B, delta, method)
  const sys = ss(d.a, d.b, matmul(C, d.a), matmul(C, d.b), { dt: 1 })
  const recurrent = toFlat(lsim(sys, tensor([...u])).y)
  const kernel = toFlat(impulse(sys, { n: u.length }).y)
  const h = freqresp(sys, [...theta]).h
  const re = toFlat(h.re)
  const im = toFlat(h.im)
  const ab = toArray(d.a) as number[][]
  // |Ā|: the modulus of the discrete eigenvalue, √det Ā for the rotation form.
  const radius = pair ? Math.sqrt(Math.abs(ab[0][0] * ab[1][1] - ab[0][1] * ab[1][0])) : Math.abs(ab[0][0])
  return { radius, kernel, recurrent, response: re.map((r, i) => Math.hypot(r, im[i])) }
}
