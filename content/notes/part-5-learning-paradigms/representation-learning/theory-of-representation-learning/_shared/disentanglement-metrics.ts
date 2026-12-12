/**
 * Disentanglement metrics on a synthetic encoder, for the figure of the disentanglement-metrics note. The metrics are
 * the engine's (omai-engine/explain): `mutualInformationGap`, `dciScores` (absolute weights of a linear regression as
 * importances), `sapScore` (squared correlations as single-coordinate prediction scores), `betaVaeScore` and
 * `factorVaeScore`; this module supplies the encoder and the factor sampler they score.
 *
 * Three ground-truth factors each take 10 equally likely levels, mapped to values in [-1, 1]. An encoder turns them
 * into a code with small Gaussian noise, in one of three ways controlled by an angle alpha:
 *
 * - `rotate`: the first two code coordinates are the first two factors rotated by alpha (entangled at 45 degrees);
 * - `split`: the first factor is spread over two coordinates, cos(alpha) v1 and sin(alpha) v1 (not compact);
 * - `drop`: the third coordinate is cos(alpha) v3 plus sin(alpha) times noise (the factor is lost at 90 degrees).
 */
import {
  betaVaeScore,
  dciScores,
  type FactorSampler,
  factorVaeScore,
  mutualInformationGap,
  sapScore,
} from 'omai-engine/explain'
import { foldIn, Generator, type Key, keyFromPath } from 'omai-engine/random'
import { toArray, type Value } from 'omai-engine/tensor'

export type EncoderMode = 'rotate' | 'split' | 'drop'

export const FACTORS = 3
export const LEVELS = 10
const NOISE = 0.05
/** The standard deviation of a factor's value, so a replacement noise keeps the coordinate's spread. */
const SPREAD = Math.sqrt((LEVELS + 1) / (3 * (LEVELS - 1)))
const SAMPLES = 1500
const BINS = 20
/** BetaVAE score: groups and pairs per group. FactorVAE score: votes and codes per vote. */
const BETA_POINTS = 500
const BETA_PAIRS = 16
const FACTOR_VOTES = 400
const FACTOR_GROUP = 50

export const METRICS = ['BetaVAE', 'FactorVAE', 'MIG', 'DCI disentanglement', 'DCI completeness', 'SAP'] as const
export type MetricName = (typeof METRICS)[number]

export interface MetricsInput {
  readonly mode: EncoderMode
  /** The angles alpha in radians. */
  readonly angles: readonly number[]
  readonly seed: number
}

export interface MetricsResult {
  readonly input: MetricsInput
  /** One score per angle for each metric. */
  readonly scores: Record<MetricName, number[]>
}

const value = (level: number) => (2 * level) / (LEVELS - 1) - 1

/** The code dimension of an encoder mode. */
export function codeSize(mode: EncoderMode): number {
  return mode === 'split' ? 4 : 3
}

/** Encode factor levels `[n][3]` with noise `[n][5]` (standard normal) into codes `[n][d]`. */
export function encode(levels: number[][], noise: number[][], mode: EncoderMode, angle: number): number[][] {
  const c = Math.cos(angle)
  const s = Math.sin(angle)
  return levels.map((l, i) => {
    const [v1, v2, v3] = l.map(value)
    const e = noise[i]
    const clean =
      mode === 'rotate'
        ? [c * v1 - s * v2, s * v1 + c * v2, v3]
        : mode === 'split'
          ? [c * v1, s * v1, v2, v3]
          : [v1, v2, c * v3 + s * SPREAD * e[4]]
    return clean.map((z, j) => z + NOISE * e[j])
  })
}

/**
 * The observations are the factor levels and the encoder's noise side by side, rows of 3 + 5 numbers, so the noise is
 * part of the draw and the encoder is a fixed function of it. With `fixed`, that factor takes that level in every row.
 */
const sampler: FactorSampler = (key: Key, n, options = {}) => {
  const g = new Generator(key)
  const levels = toArray(g.integers(0, LEVELS, [n, FACTORS])) as number[][]
  const noise = toArray(g.normal([n, 5])) as number[][]
  const fixed = options.fixed
  if (fixed !== undefined) for (const row of levels) row[fixed[0]] = fixed[1]
  return { inputs: levels.map((l, i) => [...l, ...noise[i]]), factors: levels }
}

/** The encoder of a mode and angle, on the sampler's observations. */
const encoderOf = (mode: EncoderMode, angle: number) => (inputs: Value) => {
  const rows = toArray(inputs) as number[][]
  return encode(
    rows.map((r) => r.slice(0, FACTORS)),
    rows.map((r) => r.slice(FACTORS)),
    mode,
    angle,
  )
}

/** All six scores at each angle, with the same draws at every angle. */
export function metricsStudy(input: MetricsInput, progress: (fraction: number) => void = () => {}): MetricsResult {
  const scores = Object.fromEntries(METRICS.map((m) => [m, [] as number[]])) as Record<MetricName, number[]>
  const root = keyFromPath(input.seed, 61)
  const table = sampler(foldIn(root, 0), SAMPLES)
  const levels = table.factors as number[][]
  input.angles.forEach((angle, a) => {
    const encoder = encoderOf(input.mode, angle)
    const rows = table.inputs as number[][]
    const z = encode(
      levels,
      rows.map((r) => r.slice(FACTORS)),
      input.mode,
      angle,
    )
    const dci = dciScores(z, levels, { key: foldIn(root, 1) })
    scores.BetaVAE.push(
      betaVaeScore(encoder, sampler, { key: foldIn(root, 2), points: BETA_POINTS, pairs: BETA_PAIRS }),
    )
    scores.FactorVAE.push(
      factorVaeScore(encoder, sampler, { key: foldIn(root, 3), points: FACTOR_VOTES, pairs: FACTOR_GROUP }),
    )
    scores.MIG.push(mutualInformationGap(z, levels, { bins: BINS }).mig)
    scores['DCI disentanglement'].push(dci.disentanglement)
    scores['DCI completeness'].push(dci.completeness)
    scores.SAP.push(sapScore(z, levels).sap)
    progress((a + 1) / input.angles.length)
  })
  return { input, scores }
}
