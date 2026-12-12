/**
 * The comparison study of the figure, run in the stage worker: for each repeat one sample of the largest size, its
 * nested prefixes fitted by the five estimators and scored on one held-out sample, and, for the first repeat, every
 * fitted density on the drawing grid.
 */
import { mean } from 'omai-engine/stats'
import { linspace, toFlat } from 'omai-engine/tensor'
import { targetLogDensity, targetSamples } from '../_shared/bandwidth-matrix'
import { sample, TRUE_DENSITY } from '../_shared/bimodal'
import {
  BOXES,
  type ComparisonTarget,
  ESTIMATORS,
  fitGaussian,
  fitHistogram,
  fitKernel,
  fitMixture,
  fitNearestNeighbour,
  type Fitted,
  N_TEST,
  SIZES,
  VIEWS,
} from '../_shared/comparison'

export interface ComparisonInput {
  readonly target: ComparisonTarget
  readonly seed: number
  readonly repeats: number
}

export interface ComparisonResult {
  readonly target: ComparisonTarget
  readonly sizes: number[]
  /** The mean held-out log density, `[estimator][size][repeat]`, in nats per point. */
  readonly scores: number[][][]
  /** The true density's mean held-out log density. */
  readonly truth: number
  /** The drawing grid: x values, and y values in two dimensions. */
  readonly gx: number[]
  readonly gy: number[]
  /** The true density on the grid (row-major, y outer, in two dimensions). */
  readonly truthGrid: number[]
  /** Each estimate on the grid for the first repeat, `[estimator][size][cell]`. */
  readonly panels: number[][][]
  /** The tuning value each rule chose for the first repeat, `[estimator][size]`. */
  readonly tuning: number[][]
  /** The first repeat's largest sample; its first n rows are the sample of size n. */
  readonly train: number[][]
}

const CELLS_1D = 200
const CELLS_2D = 48
/** Cells per axis of the quadrature that normalises the nearest-neighbour estimate. */
const QUADRATURE = { bimodal: 2200, banana: 90 } as const

function draws(target: ComparisonTarget, seed: number, repeat: number) {
  const maxN = SIZES[SIZES.length - 1]
  if (target === 'bimodal') {
    const train = sample(maxN, 100 * seed + repeat).map((x) => [x])
    const test = sample(N_TEST, 100 * seed + 99).map((x) => [x])
    return { train, test, logTrue: Array.from(toFlat(TRUE_DENSITY.logProb(test.map((r) => r[0])))) }
  }
  return targetSamples('banana', maxN, N_TEST, 100 * seed + repeat)
}

function trueDensityOn(target: ComparisonTarget, rows: number[][]): number[] {
  if (target === 'bimodal') return Array.from(toFlat(TRUE_DENSITY.prob(rows.map((r) => r[0]))))
  return targetLogDensity('banana', rows).map(Math.exp)
}

/** Runs the study. */
export function comparison(input: ComparisonInput, progress: (fraction: number) => void): ComparisonResult {
  const { target, seed } = input
  const repeats = Math.max(1, Math.round(input.repeats))
  const box = BOXES[target]
  const view = VIEWS[target]
  const two = target === 'banana'
  const gx = Array.from(toFlat(linspace(view[0][0], view[0][1], two ? CELLS_2D : CELLS_1D)))
  const gy = two ? Array.from(toFlat(linspace(view[1][0], view[1][1], CELLS_2D))) : []
  const gridRows = two ? gy.flatMap((y) => gx.map((x) => [x, y])) : gx.map((x) => [x])
  const first = draws(target, seed, 0)
  const test = first.test
  const scores = ESTIMATORS.map(() => SIZES.map(() => [] as number[]))
  const panels = ESTIMATORS.map(() => SIZES.map(() => [] as number[]))
  const tuning = ESTIMATORS.map(() => SIZES.map(() => 0))
  const fitters: ((train: number[][], key: number) => Fitted)[] = [
    (train) => fitHistogram(train, box),
    (train) => fitKernel(train),
    (train) => fitNearestNeighbour(train, box, QUADRATURE[target]),
    (train, key) => fitMixture(train, 5, key),
    (train, key) => fitGaussian(train, key),
  ]
  for (let r = 0; r < repeats; r++) {
    const all = r === 0 ? first.train : draws(target, seed, r).train
    SIZES.forEach((n, s) => {
      const train = all.slice(0, n)
      fitters.forEach((fit, e) => {
        const fitted = fit(train, 1000 * seed + 10 * r + s)
        scores[e][s].push(mean(fitted.density(test).map(Math.log)))
        if (r === 0) {
          panels[e][s] = fitted.density(gridRows)
          tuning[e][s] = fitted.tuning
        }
      })
      progress((r * SIZES.length + s + 1) / (repeats * SIZES.length))
    })
  }
  return {
    target,
    sizes: [...SIZES],
    scores,
    truth: mean(first.logTrue),
    gx,
    gy,
    truthGrid: trueDensityOn(target, gridRows),
    panels,
    tuning,
    train: first.train,
  }
}
