/**
 * Loss laws of language-model pretraining, composed for the notes of the pretraining-and-scaling chapter: the
 * Chinchilla form L(N, D) = E + A / N^alpha + B / D^beta, its compute-optimal and inference-aware allocations, the
 * data-constrained law of Muennighoff et al. (2023), synthetic training runs drawn from a law, and a fit of the law to
 * runs.
 *
 * `fitLossLaw`, `computeOptimal` and `inferenceOptimal` stand in for missing engine functions (a scaling-law fit
 * and its allocations; see OMAI_ENGINE_GAPS.md, pretraining-and-scaling-1). The fit is `curveFit` from
 * omai-engine/optim on the log loss; the inference-aware allocation is a root of the cost derivative by `brentq`.
 */
import { curveFit } from 'omai-engine/optim'
import { brentq } from 'omai-engine/numerics/roots'
import { Generator, keyFromPath } from 'omai-engine/random'
import { add, exp, log, mul, sliceAxis, sub, tensor, toFlat, type Value } from 'omai-engine/tensor'

/** The constants of L(N, D) = E + A / N^alpha + B / D^beta: loss in nats per token, N parameters, D tokens. */
export interface LossLaw {
  readonly E: number
  readonly A: number
  readonly B: number
  readonly alpha: number
  readonly beta: number
}

/** Besiroglu et al. (2024), the refit of Hoffmann et al.'s approach 3: about 20 tokens per parameter at the optimum. */
export const CHINCHILLA_REFIT: LossLaw = { E: 1.8172, A: 482.01, B: 2085.43, alpha: 0.3478, beta: 0.3658 }

/** Hoffmann et al. (2022), approach 3 as reported. */
export const CHINCHILLA_REPORTED: LossLaw = { E: 1.69, A: 406.4, B: 410.7, alpha: 0.34, beta: 0.28 }

/** Muennighoff et al. (2023), the base law fitted on C4, with alpha = beta. */
export const MUENNIGHOFF_C4: LossLaw = { E: 1.87, A: 521, B: 1488, alpha: 0.353, beta: 0.353 }

/** The repetition half-lives of Muennighoff et al. (2023): repeated tokens and excess parameters. */
export const R_STAR_DATA = 15.39
export const R_STAR_PARAMS = 5.31

const SUPERSCRIPT: Record<string, string> = {
  '-': '⁻',
  '0': '⁰',
  '1': '¹',
  '2': '²',
  '3': '³',
  '4': '⁴',
  '5': '⁵',
  '6': '⁶',
  '7': '⁷',
  '8': '⁸',
  '9': '⁹',
}

/** A positive number as "m × 10ᵉ" with a mantissa of `digits` significant figures (5.8 × 10²³). */
export function powerOfTen(v: number, digits = 2): string {
  if (!(v > 0) || !Number.isFinite(v)) return '–'
  const e = Math.floor(Math.log10(v))
  const m = Number((v / 10 ** e).toPrecision(digits))
  const exponent = [...String(e)].map((c) => SUPERSCRIPT[c] ?? c).join('')
  return m === 1 ? `10${exponent}` : `${m} × 10${exponent}`
}

/** Training FLOPs of N parameters on D tokens, C = 6ND. */
export const trainingFlops = (n: number, d: number) => 6 * n * d

/** The predicted loss of N parameters trained on D tokens. */
export function lawLoss(law: LossLaw, n: number, d: number): number {
  return law.E + law.A / n ** law.alpha + law.B / d ** law.beta
}

/** The compute-optimal split of C FLOPs: N = G (C/6)^(beta/(alpha+beta)), D = C / (6N), and the loss there. */
export function computeOptimal(law: LossLaw, c: number): { n: number; d: number; loss: number } {
  const g = ((law.alpha * law.A) / (law.beta * law.B)) ** (1 / (law.alpha + law.beta))
  const n = g * (c / 6) ** (law.beta / (law.alpha + law.beta))
  const d = c / (6 * n)
  return { n, d, loss: lawLoss(law, n, d) }
}

/** Loss along an isoFLOP curve: for each log10 N, the loss of N parameters on D = C / (6N) tokens. */
export function isoFlop(law: LossLaw, c: number, logNs: readonly number[]): number[] {
  return logNs.map((l) => lawLoss(law, 10 ** l, c / (6 * 10 ** l)))
}

/** Tokens that N parameters need to reach a loss (Infinity when the loss is out of reach at that size). */
export function tokensForLoss(law: LossLaw, n: number, loss: number): number {
  const rest = loss - law.E - law.A / n ** law.alpha
  return rest > 0 ? (law.B / rest) ** (1 / law.beta) : Number.POSITIVE_INFINITY
}

/** Lifetime FLOPs of a model of N parameters that reaches a loss and then serves inferenceTokens tokens. */
export function lifetimeFlops(law: LossLaw, n: number, loss: number, inferenceTokens: number) {
  const d = tokensForLoss(law, n, loss)
  return { d, training: 6 * n * d, inference: 2 * n * inferenceTokens, total: 6 * n * d + 2 * n * inferenceTokens }
}

/**
 * The model size that reaches a loss with the fewest lifetime FLOPs, 6 N D(N) + 2 N inferenceTokens (Sardana et al.
 * 2024). The derivative in u = ln N is 6ND (1 - alpha A N^-alpha / (beta R)) + 2N inferenceTokens with
 * R = loss - E - A N^-alpha; its root is found by brentq.
 */
export function inferenceOptimal(law: LossLaw, loss: number, inferenceTokens: number) {
  const slope = (u: number) => {
    const n = Math.exp(u)
    const head = law.A * n ** -law.alpha
    const rest = loss - law.E - head
    const d = (law.B / rest) ** (1 / law.beta)
    return 6 * n * d * (1 - (law.alpha * head) / (law.beta * rest)) + 2 * n * inferenceTokens
  }
  // The smallest size that can reach the loss at all, and a size far past any optimum.
  const uMin = Math.log((law.A / (loss - law.E)) ** (1 / law.alpha))
  const lo = uMin + 1e-6
  const hi = uMin + 40
  const u = slope(lo) < 0 && slope(hi) > 0 ? brentq(slope, lo, hi).root : hi
  const n = Math.exp(u)
  return { n, ...lifetimeFlops(law, n, loss, inferenceTokens) }
}

/** Effective tokens of D tokens drawn from U unique ones: U + U R* (1 - exp(-(D/U - 1) / R*)) (Muennighoff et al.). */
export function effectiveTokens(unique: number, tokens: number, rStar: number = R_STAR_DATA): number {
  if (tokens <= unique) return tokens
  const repeats = tokens / unique - 1
  return unique + unique * rStar * (1 - Math.exp(-repeats / rStar))
}

/**
 * The data-constrained loss of Muennighoff et al.: D tokens from U unique ones count as effectiveTokens, and parameters
 * beyond U_N, the compute-optimal size for U tokens, count as effective parameters with half-life R*_N.
 */
export function dataConstrainedLoss(law: LossLaw, n: number, d: number, unique: number): number {
  const ratio = ((law.alpha * law.A) / (law.beta * law.B)) ** (1 / law.alpha) // N/D at the optimum when alpha = beta
  const un = Math.min(n, ratio * unique)
  const nEff = n <= un ? n : un + un * R_STAR_PARAMS * (1 - Math.exp(-(n / un - 1) / R_STAR_PARAMS))
  return lawLoss(law, nEff, effectiveTokens(unique, d))
}

/** One training run: N parameters, D tokens, the final loss. */
export interface Run {
  readonly n: number
  readonly d: number
  readonly loss: number
}

/**
 * Synthetic runs of a family of models: every size in `sizes` trained for every multiple in `tokensPerParam`, the
 * final loss read from the law with Gaussian noise of standard deviation `noise` nats (seeded).
 */
export function syntheticRuns(
  law: LossLaw,
  sizes: readonly number[],
  tokensPerParam: readonly number[],
  noise: number,
  seed: number,
): Run[] {
  const z = toFlat(new Generator(keyFromPath(0, seed, 1)).normal([sizes.length * tokensPerParam.length]))
  return sizes.flatMap((n, i) =>
    tokensPerParam.map((r, j) => ({
      n,
      d: r * n,
      loss: lawLoss(law, n, r * n) + noise * z[i * tokensPerParam.length + j],
    })),
  )
}

/** A fitted law with the residual cost of the fit (half the sum of squared log-loss residuals). */
export interface FittedLaw extends LossLaw {
  readonly cost: number
}

/**
 * Fit L(N, D) = E + A / N^alpha + B / D^beta to runs by nonlinear least squares on the log loss, from a small grid of
 * starts, keeping the best (Hoffmann et al. fit the same form on the log loss from a grid). With `irreducible` false,
 * E is fixed at 0: a pure sum of power laws. The law is parameterised as
 * log L = log(exp(a - alpha ln N) + exp(b - beta ln D) + exp(e)), so A = exp(a), B = exp(b), E = exp(e).
 */
export function fitLossLaw(runs: readonly Run[], options: { irreducible?: boolean } = {}): FittedLaw {
  const irreducible = options.irreducible ?? true
  const lnN = tensor(runs.map((r) => Math.log(r.n)))
  const lnD = tensor(runs.map((r) => Math.log(r.d)))
  const y = runs.map((r) => Math.log(r.loss))
  // The inputs are the closed-over log sizes; curveFit's xdata only indexes the runs.
  const x = runs.map((_, i) => i)
  const model = (_xs: Value, p: unknown) => {
    const q = p as Value
    const termN = exp(sub(sliceAxis(q, 0, 0, 1), mul(sliceAxis(q, 0, 2, 3), lnN)))
    const termD = exp(sub(sliceAxis(q, 0, 1, 2), mul(sliceAxis(q, 0, 3, 4), lnD)))
    const sum = add(termN, termD)
    return log(irreducible ? add(sum, exp(sliceAxis(q, 0, 4, 5))) : sum)
  }
  let best: FittedLaw | undefined
  for (const a0 of [5, 10]) {
    for (const exponent of [0.2, 0.5]) {
      for (const e0 of irreducible ? [0, 0.5] : [0]) {
        const p0 = irreducible ? [a0, a0, exponent, exponent, e0] : [a0, a0, exponent, exponent]
        try {
          const fit = curveFit(model, x, y, p0)
          const p = toFlat(fit.popt as Value)
          const cost = fit.result.cost
          if (!Number.isFinite(cost) || (best && cost >= best.cost)) continue
          best = {
            A: Math.exp(p[0]),
            B: Math.exp(p[1]),
            alpha: p[2],
            beta: p[3],
            E: irreducible ? Math.exp(p[4]) : 0,
            cost,
          }
        } catch {
          // A start that does not converge is skipped; another start of the grid serves.
        }
      }
    }
  }
  if (!best) throw new Error('fitLossLaw: no start converged')
  return best
}
