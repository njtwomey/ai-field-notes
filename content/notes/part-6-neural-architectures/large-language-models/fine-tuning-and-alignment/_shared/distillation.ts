/**
 * The distillation figure's fits: a bimodal teacher distribution over a small vocabulary of tokens in a row, and the
 * best student from a unimodal family, q_k ∝ exp(−(k − μ)² / (2 s²)), under the forward KL divergence KL(p ‖ q), the
 * reverse KL(q ‖ p) or the Jensen–Shannon divergence. Composed from omai-engine calls (`klDivergence`,
 * `jensenShannon`, `softmax` and `lbfgs` with gradients by autodiff), started from several means.
 */
import { jensenShannon, klDivergence } from 'omai-engine/losses'
import { lbfgs } from 'omai-engine/optim'
import {
  div,
  exp,
  item,
  mul,
  neg,
  sliceAxis,
  softmax,
  square,
  sub,
  tensor,
  toFlat,
  type Tensor,
  type Value,
} from 'omai-engine/tensor'

/** The divergences a student can be fitted under. */
export type Divergence = 'forward' | 'reverse' | 'js'

/** The teacher: two Gaussian bumps over tokens 0 … V − 1, a share `weight` in the first, plus a small floor. */
export function teacher(options: {
  readonly vocabulary: number
  readonly modes: readonly [number, number]
  readonly width: number
  readonly weight: number
}): number[] {
  const { vocabulary, modes, width, weight } = options
  const bump = (k: number, m: number) => Math.exp(-((k - m) ** 2) / (2 * width * width))
  const raw = Array.from(
    { length: vocabulary },
    (_, k) => weight * bump(k, modes[0]) + (1 - weight) * bump(k, modes[1]) + 1e-3,
  )
  const total = raw.reduce((a, b) => a + b, 0)
  return raw.map((v) => v / total)
}

/** The student's probabilities for mean μ and width s. */
function studentOf(params: Value, tokens: Tensor): Value {
  const mu = sliceAxis(params, 0, 0, 1)
  const logWidth = sliceAxis(params, 0, 1, 2)
  return softmax(neg(div(square(sub(tokens, mu)), mul(exp(mul(logWidth, 2)), 2))))
}

/** The value of a divergence between the teacher p and a student q. */
function divergenceOf(kind: Divergence, p: Value | number[], q: Value | number[]): Value {
  if (kind === 'forward') return klDivergence(p, q)
  if (kind === 'reverse') return klDivergence(q, p)
  return jensenShannon(p, q)
}

/** A fitted student: its mean and width, its probabilities and all three divergences from the teacher. */
export interface StudentFit {
  readonly mu: number
  readonly width: number
  readonly q: number[]
  readonly forward: number
  readonly reverse: number
  readonly js: number
}

/** The three divergences between p and q, in nats. */
export function divergences(p: readonly number[], q: readonly number[]) {
  return {
    forward: item(klDivergence([...p], [...q])),
    reverse: item(klDivergence([...q], [...p])),
    js: item(jensenShannon([...p], [...q])),
  }
}

/**
 * The unimodal student that minimises the chosen divergence from the teacher p, by L-BFGS on (μ, log s) from each
 * start in `starts` (means) with s = 1, keeping the best.
 */
export function fitStudent(p: readonly number[], kind: Divergence, starts: readonly number[]): StudentFit {
  const tokens = tensor(p.map((_, k) => k))
  const target = tensor([...p])
  let best: { x: number[]; fun: number } | null = null
  for (const mu0 of starts) {
    const result = lbfgs((params) => divergenceOf(kind, target, studentOf(params as Value, tokens)), [mu0, 0], {
      maxIterations: 200,
    })
    const x = [...toFlat(result.x as Tensor)]
    if (!best || result.fun < best.fun) best = { x, fun: result.fun }
  }
  const [mu, logWidth] = (best as { x: number[] }).x
  const q = [...toFlat(studentOf(tensor([mu, logWidth]), tokens) as Tensor)]
  return { mu, width: Math.exp(logWidth), q, ...divergences(p, q) }
}
