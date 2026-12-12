/**
 * The noise-contrastive estimation study of the figure, run in the stage worker: one fit at the chosen noise ratio and
 * width beside maximum likelihood, and the fitted model's total mass over a sweep of noise ratios and noise draws.
 */
import { linspace, toFlat } from 'omai-engine/tensor'
import { DOMAIN, ise, sample, trueDensityAt } from '../_shared/bimodal'
import { densityOf, fitMle, fitNce, setup } from '../_shared/nce'

export interface NceInput {
  readonly n: number
  readonly nu: number
  readonly noiseScale: number
  readonly seed: number
}

export interface NceResult {
  readonly data: number[]
  readonly grid: number[]
  readonly truth: number[]
  readonly noise: number[]
  readonly nce: number[]
  readonly mle: number[]
  readonly c: number
  readonly cMle: number
  readonly logMass: number
  readonly iseNce: number
  readonly iseMle: number
  /** Noise ratios of the sweep, one entry per (ratio, draw) pair. */
  readonly sweepNu: number[]
  /** log ∫ p̃ of each sweep fit. */
  readonly sweepLogMass: number[]
}

const GRID = Array.from(toFlat(linspace(DOMAIN[0], DOMAIN[1], 240)))
const TRUTH = trueDensityAt(GRID)
const SWEEP = [1, 2, 4, 8, 16, 32, 64]
const DRAWS = 5

/** Runs the study. */
export function nceStudy(input: NceInput, progress: (fraction: number) => void): NceResult {
  const data = sample(input.n, 17)
  const problem = { data, nu: input.nu, noiseScale: input.noiseScale, seed: input.seed }
  const fit = fitNce(problem)
  const mle = fitMle(problem)
  const nce = densityOf(problem, fit, GRID)
  const mleCurve = densityOf(problem, mle, GRID)
  const { noise } = setup(problem)
  progress(0.2)
  const sweepNu: number[] = []
  const sweepLogMass: number[] = []
  SWEEP.forEach((nu, i) => {
    for (let d = 0; d < DRAWS; d++) {
      sweepNu.push(nu)
      sweepLogMass.push(fitNce({ ...problem, nu, seed: 1000 + 10 * d + input.seed }).logMass)
    }
    progress(0.2 + (0.8 * (i + 1)) / SWEEP.length)
  })
  return {
    data,
    grid: GRID,
    truth: TRUTH,
    noise: Array.from(toFlat(noise.prob(GRID))),
    nce,
    mle: mleCurve,
    c: fit.c,
    cMle: mle.c,
    logMass: fit.logMass,
    iseNce: ise(GRID, nce, TRUTH),
    iseMle: ise(GRID, mleCurve, TRUTH),
    sweepNu,
    sweepLogMass,
  }
}
