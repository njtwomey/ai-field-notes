/**
 * The fit of the growth-chart GAMLSS figure, run in the stage worker. The data come from ./growth-chart; each of the
 * first `smooths` parameters of the family gets a P-spline smooth of age (12 basis functions) and the rest are
 * constants. The fit is omai-engine's `gamlssAlgorithm` in `rs` mode: each cycle updates the parameters in turn, each
 * by a penalised Newton step on its own coefficients with the others held fixed, its smoothing parameters chosen on the
 * working model by the Laplace approximation to its marginal likelihood. The cycles start, as Rigby and
 * Stasinopoulos's RS algorithm does, from the family's starting values (`init: 'start'`): the intercepts at the
 * family's constants and the smooths at zero. The Box–Cox Cole–Green family is omai's `gamlssExtended('bccg')` (μ on
 * the identity link), which starts at its log-normal limit (ν nudged off 0, see `BCCG_NU_START`). Every cycle is kept with its global deviance, EDF per
 * parameter, GAIC(2), parameter curves and centile curves, and the shares of the data outside the fitted 3rd and 97th
 * centiles.
 */
import { families } from 'omai-engine/dists'
import {
  evaluateDesign,
  extendedModel,
  GAMLSS_DEFAULTS,
  gamlssAlgorithm,
  s,
  type ExtendedModel,
  type ExtendedState,
} from 'omai-engine/gam'
import { keyFromPath } from 'omai-engine/random'
import { fromStorage, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { distributionalFamily } from './distributional-families'
import { growthChart } from './growth-chart'

export type GrowthFamily = 'normal' | 'student-t' | 'box-cox-cole-green'

/**
 * ν's start for BCCG: omai's start is the log-normal limit ν = 0, where its ν derivatives are zero (the ν = 0 branch
 * of the density is taken as constant in ν), so the cycles would never move ν. A start of 0.001 keeps the log-normal
 * limit in every other respect.
 */
const BCCG_NU_START = 1e-3

function familyOf(name: GrowthFamily): families.ExtendedFamily {
  if (name !== 'box-cox-cole-green') return families.gamlssExtended(name === 'normal' ? 'normal' : 'studentT')
  const bccg = families.gamlssExtended('bccg')
  return {
    ...bccg,
    start: (y, w) => {
      const [mu, logSigma] = bccg.start(y, w)
      return [mu, logSigma, BCCG_NU_START]
    },
  }
}

/** What the page asks for: the settings, the cycle cap, the ages of the curves and the centile levels. */
export interface GrowthFitInput {
  readonly family: GrowthFamily
  readonly smooths: number
  readonly n: number
  readonly seed: number
  readonly maxCycles: number
  readonly ages: readonly number[]
  readonly levels: readonly number[]
}

/** One RS cycle (cycle 0 is the start). */
export interface GrowthCycle {
  /** Global deviance −2ℓ. */
  readonly deviance: number
  /** EDF per parameter (at the start, its number of coefficients). */
  readonly edf: number[]
  /** GD + 2 · total EDF. */
  readonly gaic: number
  /** Each parameter on its natural scale at the ages. */
  readonly theta: number[][]
  /** The centile curve of each level at the ages. */
  readonly centiles: number[][]
  /** Percentages below the fitted 3rd and above the 97th centile among ages in [0, 6) and in [12, 18]. */
  readonly young: string
  readonly old: string
}

export interface GrowthRun {
  readonly settings: { family: GrowthFamily; smooths: number; n: number; seed: number }
  readonly x: number[]
  readonly y: number[]
  /** The names of the family's parameters. */
  readonly parameters: string[]
  readonly cycles: GrowthCycle[]
  readonly converged: boolean
}

/** Each parameter on its natural scale at rows whose designs (one per predictor) are given. */
function thetaAt(
  model: ExtendedModel,
  designs: readonly Float64Array[],
  m: number,
  beta: readonly number[],
): number[][] {
  return model.predictors.map((pr, k) => {
    const X = designs[k]
    const eta = new Float64Array(m)
    for (let i = 0; i < m; i++) {
      let e = 0
      for (let j = 0; j < pr.width; j++) e += X[i * pr.width + j] * beta[pr.offset + j]
      eta[i] = e
    }
    const link = model.family!.links[k]
    return Array.from(toFlat(link.inverse(fromStorage(eta, [m], 'float64'))))
  })
}

/** Fit the growth-chart GAMLSS by RS cycles from the family's starting values, keeping every cycle. */
export function fitGrowth(input: GrowthFitInput, progress: (fraction: number) => void): GrowthRun {
  const { family: name, smooths, n, seed, maxCycles, ages, levels } = input
  const { x, y } = growthChart(seed, n)
  const family = familyOf(name)
  const K = family.predictors.length
  const terms = Array.from({ length: K }, (_, k) => (k < smooths ? [s(0, { basis: 'ps', k: 12 })] : []))
  const rows = x.map((a) => [a])
  const model = extendedModel(rows, y, family, terms)
  const key = keyFromPath(seed, 'gamlss-growth')
  const rs = gamlssAlgorithm(model, { ...GAMLSS_DEFAULTS, mode: 'rs', init: 'start' }, key)
  const states: ExtendedState[] = []
  for (const { state } of iterate(rs, { key, maxSteps: maxCycles })) {
    states.push(state)
    progress(states.length / (maxCycles + 1))
  }

  const figureFamily = distributionalFamily(name)
  const ageRows = ages.map((a) => [a])
  const atAges = model.predictors.map((pr) => evaluateDesign(pr.design, ageRows).X)
  const atData = model.predictors.map((pr) => evaluateDesign(pr.design, rows).X)
  const between = (lo: number, hi: number) => x.flatMap((a, i) => (a >= lo && a < hi ? [i] : []))
  const young = between(0, 6)
  const old = between(12, 19)
  const cycles = states.map((state): GrowthCycle => {
    const theta = thetaAt(model, atAges, ages.length, state.beta)
    const fitted = thetaAt(model, atData, n, state.beta)
    const low = figureFamily.quantile(0.03, fitted)
    const high = figureFamily.quantile(0.97, fitted)
    const pct = (idx: number[], f: (i: number) => boolean) => ((100 * idx.filter(f).length) / idx.length).toFixed(1)
    const shares = (idx: number[]) => `${pct(idx, (i) => y[i] < low[i])}% / ${pct(idx, (i) => y[i] > high[i])}%`
    const edf = model.predictors.map((pr) =>
      state.edfCoef.slice(pr.offset, pr.offset + pr.width).reduce((a, b) => a + b, 0),
    )
    const deviance = -2 * state.logLik
    return {
      deviance,
      edf,
      gaic: deviance + 2 * edf.reduce((a, b) => a + b, 0),
      theta,
      centiles: levels.map((level) => figureFamily.quantile(level, theta)),
      young: shares(young),
      old: shares(old),
    }
  })
  return {
    settings: { family: name, smooths, n, seed },
    x,
    y,
    parameters: [...family.predictors],
    cycles,
    converged: states[states.length - 1].converged,
  }
}
