/**
 * A stack of residual blocks with ReLU feed-forward branches only, at initialisation, in the post-norm or the pre-norm
 * arrangement: the per-layer gradient norm of each block's second weight matrix and the residual-stream RMS after each
 * block, averaged over a few random draws. Width D, hidden width 4D, T random tokens, fan-in initialisation, and a
 * random linear loss on the output (normalised once more at the end of the pre-norm stack).
 */
import { grad } from 'omai-engine/autodiff'
import { layerNorm } from 'omai-engine/nn'
import { Generator, keyFromPath } from 'omai-engine/random'
import {
  add,
  item,
  matmul,
  mean,
  mul,
  norm,
  relu,
  sqrt,
  square,
  sum,
  type Tensor,
  type Value,
} from 'omai-engine/tensor'

export const D = 32
export const H = 4 * D
export const T = 16
export const SEEDS = 2
const EPS = 1e-6

export type NormMode = 'post' | 'pre'

/** Per-layer gradient norms of the branch output matrix and per-layer residual RMS, averaged over seeds. */
export function simulateNormStack(depth: number, mode: NormMode): { grad: number[]; rms: number[] } {
  const gradNorms = new Array<number>(depth).fill(0)
  const rms = new Array<number>(depth).fill(0)
  for (let seed = 0; seed < SEEDS; seed++) {
    const r = new Generator(keyFromPath(0, 101 + seed))
    const W1: Tensor[] = Array.from({ length: depth }, () => r.normal([D, H], 0, Math.sqrt(1 / D)))
    const W2: Tensor[] = Array.from({ length: depth }, () => r.normal([H, D], 0, Math.sqrt(1 / H)))
    const x0 = r.normal([T, D])
    const u = r.normal([T, D])
    const one = stackGradients(W1, W2, x0, u, mode)
    one.grad.forEach((v, l) => (gradNorms[l] += v / SEEDS))
    one.rms.forEach((v, l) => (rms[l] += v / SEEDS))
  }
  return { grad: gradNorms, rms }
}

/**
 * One draw: the Frobenius norm of the gradient of the loss sum(u * output) with respect to each block's second weight
 * matrix, and the residual-stream RMS after each block, for first-layer weights W1 [D, H], second-layer weights
 * W2 [H, D], input x0 [T, D] and loss direction u [T, D].
 */
export function stackGradients(
  W1: readonly Tensor[],
  W2: readonly Tensor[],
  x0: Tensor,
  u: Tensor,
  mode: NormMode,
): { grad: number[]; rms: number[] } {
  const ln = (v: Value) => layerNorm(v, D, { eps: EPS })
  /** The stack's output for second-layer weights w2, and the stream after each block. */
  const forward = (w2: readonly Value[]) => {
    let x: Value = x0
    const streams: Value[] = []
    for (let l = 0; l < W1.length; l++) {
      const a = relu(matmul(mode === 'post' ? x : ln(x), W1[l]))
      const s = add(x, matmul(a, w2[l]))
      x = mode === 'post' ? ln(s) : s
      streams.push(x)
    }
    return { out: mode === 'post' ? x : ln(x), streams }
  }
  const rms = forward(W2).streams.map((x) => item(sqrt(mean(square(x)))))
  const g = grad((w2: readonly Value[]) => sum(mul(u, forward(w2).out)))(W2)
  return { grad: g.map((gl) => item(norm(gl))), rms }
}
