/**
 * Bias and variance of extra-trees against a random forest, on omai's forests: both ensembles are refitted to R
 * training sets drawn from one 1-D curve with fresh noise, and their predictions on a grid give the mean fit, the
 * spread across training sets and the integrated squared bias and variance. In one dimension the random forest's
 * feature sampling does nothing, so it is bagged CART trees; extra-trees draw one random threshold per node and use every
 * row.
 */
import { extraTreesRegressor, randomForestRegressor } from 'omai-engine/ensembles'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

export const ET_RANGE: [number, number] = [0, 1]
/** A smooth curve with one sharp bend, so that piecewise-constant and piecewise-linear averages differ. */
export const etTruth = (x: number) => Math.sin(2 * Math.PI * x) + 2 * Math.max(0, x - 0.6)
export const ET_GRID = Array.from({ length: 101 }, (_, i) => i / 100)

export const ET_METHODS = ['random forest', 'extra-trees'] as const

export type EtInput = { n: number; noise: number; trees: number; minSplit: number; replicates: number; seed: number }

export type EtMethodResult = {
  /** fits[r][g]: the ensemble fitted to training set r, on ET_GRID. */
  fits: number[][]
  /** Mean over training sets, on ET_GRID. */
  mean: number[]
  /** Standard deviation over training sets, on ET_GRID. */
  sd: number[]
  /**
   * Squared bias and variance averaged over the grid; their sum is the expected squared error minus the noise. The
   * squared bias subtracts variance / R, the part of (mean fit − truth)² that comes from averaging only R fits.
   */
  bias2: number
  variance: number
}

export type EtResult = { methods: EtMethodResult[]; first: { x: number[]; y: number[] } }

/** n points on [0, 1] with Gaussian noise, from a seeded generator. */
export function etRows(n: number, noise: number, seed: number, part: number): { x: number[]; y: number[] } {
  const g = new Generator(keyFromPath(seed, part))
  const x = Array.from(toFlat(g.uniform([n], 0, 1)))
  const e = Array.from(toFlat(g.normal([n], 0, noise)))
  return { x, y: x.map((v, i) => etTruth(v) + e[i]) }
}

function summarise(fits: number[][]): EtMethodResult {
  const R = fits.length
  const G = ET_GRID.length
  const mean = ET_GRID.map((_, g) => fits.reduce((a, f) => a + f[g], 0) / R)
  const sd = ET_GRID.map((_, g) => Math.sqrt(fits.reduce((a, f) => a + (f[g] - mean[g]) ** 2, 0) / Math.max(1, R - 1)))
  const variance = sd.reduce((a, s) => a + s * s, 0) / G
  const raw = ET_GRID.reduce((a, x, g) => a + (mean[g] - etTruth(x)) ** 2, 0) / G
  return { fits, mean, sd, bias2: Math.max(0, raw - variance / R), variance }
}

/** Refit a random forest and extra-trees to `replicates` training sets and summarise their fits on the grid. */
export function biasVarianceStudy(input: EtInput, progress: (f: number) => void = () => {}): EtResult {
  const { n, noise, trees, minSplit, replicates, seed } = input
  const grid = ET_GRID.map((v) => [v])
  const fits: number[][][] = [[], []]
  let first = { x: [] as number[], y: [] as number[] }
  for (let r = 0; r < replicates; r++) {
    const rows = etRows(n, noise, seed, 100 + r)
    if (r === 0) first = rows
    const data = { x: rows.x.map((v) => [v]), y: rows.y }
    const makers = [
      () => randomForestRegressor({ nEstimators: trees, minSamplesSplit: minSplit }),
      () => extraTreesRegressor({ nEstimators: trees, minSamplesSplit: minSplit }),
    ]
    makers.forEach((make, m) => {
      const fitted = make().fit(data, { key: keyFromPath(seed, 200 + r, m) })
      fits[m].push(Array.from(toFlat(fitted.predict(grid))))
    })
    progress((r + 1) / replicates)
  }
  return { methods: fits.map(summarise), first }
}
