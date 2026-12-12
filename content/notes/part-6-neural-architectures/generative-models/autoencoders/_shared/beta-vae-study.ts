/**
 * A β sweep of small VAEs on two known factors, for the figure of the β-VAE note. Each run is `autoencoderRun` (an
 * omai `mlp` encoder and decoder trained with Adam on the β-weighted ELBO); the disentanglement score is the
 * engine's `mutualInformationGap`.
 *
 * The data: two independent factors v₁, v₂ ~ U(−1, 1) placed in the plane along unit directions u₁ and u₂ with
 * amplitudes 1 and 0.6, plus Gaussian noise of standard deviation 0.05: x = v₁ u₁ + 0.6 v₂ u₂ + ε. u₁ points at 30°
 * and u₂ at 30° + `angle`. At 90° the factor directions are the data's principal axes; at smaller angles they are not.
 */
import { mutualInformationGap } from 'omai-engine/explain'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'
import { autoencoderRun } from './autoencoder-run'

/** Training rows. */
export const ROWS = 400
/** Amplitude of the second factor (the first has 1). */
export const SECOND = 0.6
const NOISE = 0.05
const LEVELS = 10
/** Factor values of the probe grid's lines and of the points along each line. */
export const GRID_LINES = [-1, -0.5, 0, 0.5, 1]
export const GRID_POINTS = Array.from({ length: 11 }, (_, i) => -1 + i / 5)

export interface BetaStudyInput {
  readonly betas: readonly number[]
  /** Angle between the two factor directions in the data, in degrees. */
  readonly angle: number
  readonly steps: number
  readonly seed: number
}

export interface BetaStudyPoint {
  readonly beta: number
  /** Mean KL(q ‖ p) over the training rows, nats. */
  readonly rate: number
  /** Mean squared reconstruction error over 2σ², nats up to a constant. */
  readonly distortion: number
  readonly mig: number
  /** Normalised mutual-information gap of each factor. */
  readonly perFactor: number[]
  /** Mean KL of each latent coordinate. */
  readonly klPerDim: number[]
  /** |correlation| of code coordinate j with factor k, row-major 2 × 2. */
  readonly correlation: number[]
  /** Codes of the training rows, ROWS × 2 row-major. */
  readonly codes: number[]
  /** Codes of the probe grid: first the lines of constant v₂ (v₁ varies), then those of constant v₁. */
  readonly grid: number[]
  readonly diverged: boolean
}

export interface BetaStudyResult {
  readonly input: BetaStudyInput
  readonly points: BetaStudyPoint[]
  /** The training rows' factors, ROWS × 2 row-major. */
  readonly factors: number[]
}

const radians = (deg: number) => (deg * Math.PI) / 180

/** The observation of factors (v₁, v₂) without noise. */
export function observe(v1: number, v2: number, angle: number): [number, number] {
  const a1 = radians(30)
  const a2 = radians(30 + angle)
  return [v1 * Math.cos(a1) + SECOND * v2 * Math.cos(a2), v1 * Math.sin(a1) + SECOND * v2 * Math.sin(a2)]
}

/** The training set: factors and noisy observations, the same for every run. */
export function twoFactorData(angle: number): { v: number[][]; x: number[][] } {
  const g = new Generator(keyFromPath(0, 71))
  const v = toArray(g.uniform([ROWS, 2], -1, 1)) as number[][]
  const e = toArray(g.normal([ROWS, 2])) as number[][]
  const x = v.map(([v1, v2], i) => {
    const [a, b] = observe(v1, v2, angle)
    return [a + NOISE * e[i][0], b + NOISE * e[i][1]]
  })
  return { v, x }
}

/** The probe grid's rows: lines of constant v₂, then lines of constant v₁. */
export function probeGrid(angle: number): number[][] {
  const along = GRID_LINES.flatMap((c) => GRID_POINTS.map((s) => observe(s, c, angle)))
  const across = GRID_LINES.flatMap((c) => GRID_POINTS.map((s) => observe(c, s, angle)))
  return [...along, ...across]
}

const correlation = (a: readonly number[], b: readonly number[]) => {
  const n = a.length
  const ma = a.reduce((s, x) => s + x, 0) / n
  const mb = b.reduce((s, x) => s + x, 0) / n
  let sab = 0
  let saa = 0
  let sbb = 0
  for (let i = 0; i < n; i++) {
    sab += (a[i] - ma) * (b[i] - mb)
    saa += (a[i] - ma) ** 2
    sbb += (b[i] - mb) ** 2
  }
  return saa > 0 && sbb > 0 ? sab / Math.sqrt(saa * sbb) : 0
}

/**
 * Train one VAE with a two-dimensional latent per β and score each.
 *
 * @param input - The β values, the angle between the factor directions, the training length and the seed.
 * @param progress - Called with the fraction of runs done.
 * @returns One point per β.
 */
export function betaStudy(input: BetaStudyInput, progress: (fraction: number) => void = () => {}): BetaStudyResult {
  const { v, x } = twoFactorData(input.angle)
  const probe = probeGrid(input.angle)
  const levels = v.map((r) => r.map((u) => Math.min(LEVELS - 1, Math.floor(((u + 1) / 2) * LEVELS))))
  const points = input.betas.map((beta, b) => {
    const run = autoencoderRun(
      { x },
      {
        kind: 'vae',
        latent: 2,
        hidden: [24, 24],
        beta,
        observationSd: 0.1,
        steps: input.steps,
        stepSize: 3e-3,
        batchSize: 64,
        checkpoints: 1,
        shown: 1,
        samples: 0,
        probe,
        seed: input.seed,
      },
      (f) => progress((b + f) / input.betas.length),
    )
    const last = run.checkpoints[run.checkpoints.length - 1]
    const z = Array.from({ length: ROWS }, (_, i) => last.codes.slice(2 * i, 2 * i + 2))
    const mig = mutualInformationGap(z, levels, { bins: 20 })
    const h = run.history
    const k = h.step.length - 1
    const corr = [0, 1].flatMap((j) =>
      [0, 1].map((f) =>
        Math.abs(
          correlation(
            z.map((r) => r[j]),
            v.map((r) => r[f]),
          ),
        ),
      ),
    )
    return {
      beta,
      rate: h.regulariser[k] ?? Number.NaN,
      distortion: h.reconstruction[k] ?? Number.NaN,
      mig: mig.mig,
      perFactor: [...mig.perFactor],
      klPerDim: h.klPerDim[k] ?? [],
      correlation: corr,
      codes: last.codes,
      grid: last.probeCodes,
      diverged: run.diverged,
    }
  })
  return { input, points, factors: v.flat() }
}
