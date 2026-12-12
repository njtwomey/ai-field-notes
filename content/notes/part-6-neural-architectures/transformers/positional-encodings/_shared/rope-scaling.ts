/**
 * Rotary frequencies after context extension: position interpolation (Chen et al. 2023), NTK-aware scaling and YaRN's
 * NTK-by-parts ramp and attention temperature (Peng et al. 2024). omai-engine's `rotaryAngles` has linear position
 * interpolation (`scale`) but not the NTK-aware base or YaRN's per-pair ramp, so this module stands in for those options
 * (gap `rotaryAngles` scaling, positional-encodings-1 in OMAI_ENGINE_GAPS.md).
 */

/** How the frequencies are changed: not at all, position interpolation, NTK-aware base, or YaRN. */
export type RopeScaling = 'none' | 'pi' | 'ntk' | 'yarn'

/** The rotary set-up and the extension. */
export interface RopeScalingOptions {
  /** Rotated width d (even): d / 2 pairs. */
  readonly dim: number
  /** Frequency base b (10,000 in RoFormer and Llama 2). */
  readonly base: number
  /** Training length L in tokens. */
  readonly trainLength: number
  /** Extension factor s = L' / L (at least 1). */
  readonly factor: number
  /** YaRN: pairs with fewer than alpha rotations in L tokens are fully interpolated (default 1). */
  readonly alpha?: number
  /** YaRN: pairs with more than beta rotations in L tokens are left alone (default 32). */
  readonly beta?: number
}

/** The original frequencies theta_i = b^(-2i / d), i = 0, ..., d / 2 - 1. */
export const ropeThetas = (dim: number, base: number): number[] =>
  Array.from({ length: Math.floor(dim / 2) }, (_, i) => base ** ((-2 * i) / dim))

/** YaRN's ramp gamma(r): 0 below alpha rotations, 1 above beta, linear in between. */
export function yarnRamp(r: number, alpha: number, beta: number): number {
  if (r <= alpha) return 0
  if (r >= beta) return 1
  return (r - alpha) / (beta - alpha)
}

/** The base b' = b s^(d / (d - 2)) of NTK-aware scaling. */
export const ntkBase = (dim: number, base: number, factor: number): number => base * factor ** (dim / (dim - 2))

/** The factor YaRN multiplies the logits by: 1 / t = (0.1 ln s + 1)^2. */
export const yarnLogitScale = (factor: number): number => (0.1 * Math.log(factor) + 1) ** 2

/** The frequencies theta'_i after the given extension. */
export function scaledThetas(scaling: RopeScaling, options: RopeScalingOptions): number[] {
  const { dim, base, trainLength, factor, alpha = 1, beta = 32 } = options
  const theta = ropeThetas(dim, base)
  switch (scaling) {
    case 'none':
      return theta
    case 'pi':
      return theta.map((t) => t / factor)
    case 'ntk':
      return ropeThetas(dim, ntkBase(dim, base, factor))
    case 'yarn':
      return theta.map((t) => {
        const g = yarnRamp((trainLength * t) / (2 * Math.PI), alpha, beta)
        return (1 - g) * (t / factor) + g * t
      })
  }
}

/** Rotations of each pair within a context: length theta_i / (2 pi). */
export const rotationsWithin = (thetas: readonly number[], length: number): number[] =>
  thetas.map((t) => (length * t) / (2 * Math.PI))

/**
 * Range of angles a pair takes over the extended context, over the range it took in training: min(L' theta'_i, 2 pi)
 * / min(L theta_i, 2 pi). 1 means no angle is new; above 1, the pair reaches angles it never saw.
 */
export function angleRangeRatio(scaled: readonly number[], options: RopeScalingOptions): number[] {
  const theta = ropeThetas(options.dim, options.base)
  const turn = 2 * Math.PI
  const extended = options.trainLength * options.factor
  return scaled.map(
    (t, i) => Math.min(extended * t, turn) / Math.min(options.trainLength * (theta[i] ?? Number.NaN), turn),
  )
}

/** The pair index (continuous) at which a pair makes r rotations in L tokens; the inverse of L theta_i / (2 pi). */
export const pairAtRotations = (r: number, dim: number, base: number, trainLength: number): number =>
  ((dim / 2) * Math.log(trainLength / (2 * Math.PI * r))) / Math.log(base)

/** The rotations in L tokens of the pair at continuous index i. */
export const rotationsAtPair = (i: number, dim: number, base: number, trainLength: number): number =>
  (trainLength * base ** ((-2 * i) / dim)) / (2 * Math.PI)
