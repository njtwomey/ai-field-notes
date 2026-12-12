/**
 * Published constants of the Chinchilla loss law L(N, D) = E + A / N^alpha + B / D^beta (loss in nats per token, N
 * parameters, D tokens) and figure helpers for the notes of the pretraining-and-scaling chapter: isoFLOP curves,
 * lifetime FLOPs with inference, synthetic training runs and axis labels. The law, its fit and its allocations are the
 * engine's (`scalingLawLoss`, `fitScalingLaw`, `computeOptimal`, `tokensForLoss`, `inferenceOptimal`,
 * `effectiveTokens`, `dataConstrainedLoss` in omai-engine/stats).
 */
import { Generator, keyFromPath } from 'omai-engine/random'
import { type ScalingLaw, type ScalingRun, scalingLawLoss, tokensForLoss } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'

/** Besiroglu et al. (2024), the refit of Hoffmann et al.'s approach 3: about 20 tokens per parameter at the optimum. */
export const CHINCHILLA_REFIT: ScalingLaw = { E: 1.8172, A: 482.01, B: 2085.43, alpha: 0.3478, beta: 0.3658 }

/** Hoffmann et al. (2022), approach 3 as reported. */
export const CHINCHILLA_REPORTED: ScalingLaw = { E: 1.69, A: 406.4, B: 410.7, alpha: 0.34, beta: 0.28 }

/** Muennighoff et al. (2023), the base law fitted on C4, with alpha = beta. */
export const MUENNIGHOFF_C4: ScalingLaw = { E: 1.87, A: 521, B: 1488, alpha: 0.353, beta: 0.353 }

/** The repetition half-life of Muennighoff et al. (2023) for repeated tokens, in epochs. */
export const R_STAR_DATA = 15.39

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

/** Loss along an isoFLOP curve: for each log10 N, the loss of N parameters on D = C / (6N) tokens. */
export function isoFlop(law: ScalingLaw, c: number, logNs: readonly number[]): number[] {
  return logNs.map((l) => scalingLawLoss(law, 10 ** l, c / (6 * 10 ** l)))
}

/** Lifetime FLOPs of a model of N parameters that reaches a loss and then serves inferenceTokens tokens. */
export function lifetimeFlops(law: ScalingLaw, n: number, loss: number, inferenceTokens: number) {
  const d = tokensForLoss(law, n, loss)
  return { d, training: 6 * n * d, inference: 2 * n * inferenceTokens, total: 6 * n * d + 2 * n * inferenceTokens }
}

/**
 * Synthetic runs of a family of models: every size in `sizes` trained for every multiple in `tokensPerParam`, the
 * final loss read from the law with Gaussian noise of standard deviation `noise` nats (seeded).
 */
export function syntheticRuns(
  law: ScalingLaw,
  sizes: readonly number[],
  tokensPerParam: readonly number[],
  noise: number,
  seed: number,
): ScalingRun[] {
  const z = toFlat(new Generator(keyFromPath(0, seed, 1)).normal([sizes.length * tokensPerParam.length]))
  return sizes.flatMap((n, i) =>
    tokensPerParam.map((r, j) => ({
      n,
      d: r * n,
      loss: scalingLawLoss(law, n, r * n) + noise * z[i * tokensPerParam.length + j],
    })),
  )
}
