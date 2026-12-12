/**
 * The bandwidth-selection study of the figure, run in the stage worker: one bimodal sample, the bandwidth each selector
 * picks, the kernel estimate at each, and the least-squares cross-validation score beside the true integrated squared
 * error over a grid of bandwidths.
 */
import { bandwidthCriterion, bandwidthCrossValidation, bandwidthSilverman, gaussianKde, std } from 'omai-engine/stats'
import { linspace, toFlat } from 'omai-engine/tensor'
import { bandwidthSheatherJones } from '../_shared/bandwidth'
import { DOMAIN, integrate, ise, sample, trueDensityAt } from '../_shared/bimodal'

export interface SelectorsInput {
  readonly n: number
  readonly seed: number
}

export interface Selection {
  readonly name: string
  readonly h: number
  readonly estimate: number[]
  readonly ise: number
}

export interface SelectorsResult {
  readonly data: number[]
  readonly grid: number[]
  readonly truth: number[]
  readonly selections: Selection[]
  readonly hs: number[]
  /** The least-squares cross-validation score plus R(f) = ∫f², an unbiased estimate of the MISE at each h. */
  readonly lscv: number[]
  /** The integrated squared error of the estimate on this sample at each h. */
  readonly ise: number[]
  readonly bestH: number
}

const GRID = Array.from(toFlat(linspace(DOMAIN[0], DOMAIN[1], 240)))
const TRUTH = trueDensityAt(GRID)
const ROUGHNESS = integrate(
  GRID,
  TRUTH.map((f) => f * f),
)
const HS = Array.from(toFlat(linspace(0.06, 1.2, 39)))

/** Runs the study for one sample. */
export function selectors(input: SelectorsInput, progress: (fraction: number) => void): SelectorsResult {
  const data = sample(input.n, input.seed)
  const sd = std(data, { ddof: 1 })
  const estimateAt = (h: number) => Array.from(toFlat(gaussianKde(data, { bandwidth: h / sd }).evaluate(GRID)))
  const picks: [string, () => number][] = [
    ["Silverman's rule", () => bandwidthSilverman(data)],
    ['least-squares CV', () => bandwidthCrossValidation(data, { method: 'least-squares' })],
    ['Sheather–Jones', () => bandwidthSheatherJones(data)],
    ['likelihood CV', () => bandwidthCrossValidation(data, { method: 'likelihood' })],
  ]
  const selections = picks.map(([name, pick], i) => {
    const h = pick()
    const estimate = estimateAt(h)
    progress((0.5 * (i + 1)) / picks.length)
    return { name, h, estimate, ise: ise(GRID, estimate, TRUTH) }
  })
  const lscv: number[] = []
  const errors: number[] = []
  HS.forEach((h, i) => {
    lscv.push(ROUGHNESS - bandwidthCriterion(data, h, { method: 'least-squares' }))
    errors.push(ise(GRID, estimateAt(h), TRUTH))
    progress(0.5 + (0.5 * (i + 1)) / HS.length)
  })
  return {
    data,
    grid: GRID,
    truth: TRUTH,
    selections,
    hs: HS,
    lscv,
    ise: errors,
    bestH: HS[errors.indexOf(Math.min(...errors))],
  }
}
