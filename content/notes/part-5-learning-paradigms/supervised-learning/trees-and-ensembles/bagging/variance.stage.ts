import { Generator } from 'omai-engine/random'
import { linspace, toFlat } from 'omai-engine/tensor'
import { decisionTreeRegressor } from 'omai-engine/trees'

export const N = 50
export const NOISE = 0.5
export const REPLICATES = 40
export const B_MAX = 50
const TEST = toFlat(linspace(0.02, 0.98, 25))
export const GRID = toFlat(linspace(0, 1, 201))
export const truth = (x: number) => Math.sin(2 * Math.PI * x)

/** What the variance study is run with: the trees' minimum leaf size and the bootstrap sample size as a fraction of n. */
export type VarianceInput = { minLeaf: number; fraction: number }

/** The study's result: variance of the bag of the first B trees for B = 1..B_MAX, σ², ρ and the first replicate. */
export type VarianceResult = {
  empirical: number[]
  sigma2: number
  rho: number
  /** Predictions on GRID of every tree fitted to the first training set. */
  treeCurves: number[][]
  firstData: { x: number[]; y: number[] }
}

/**
 * Bagged regression trees (omai's `decisionTreeRegressor`, unpruned) on 40 replicate training sets. The spread of the
 * bagged prediction across replicates is its variance; σ² is the variance of one tree and ρσ² the covariance of two
 * trees grown on bootstrap samples of the same training set.
 */
export function simulate(
  { minLeaf, fraction }: VarianceInput,
  progress: (f: number) => void = () => {},
): VarianceResult {
  const g = new Generator(7)
  const tree = decisionTreeRegressor({ minSamplesLeaf: minLeaf, record: 0 })
  const testRows = TEST.map((v) => [v])
  // preds[r][k][t]: tree k of replicate r at test point t.
  const preds: number[][][] = []
  let treeCurves: number[][] = []
  let firstData = { x: [] as number[], y: [] as number[] }
  const m = Math.max(2, Math.round(fraction * N))
  for (let r = 0; r < REPLICATES; r++) {
    const x = toFlat(g.uniform([N]))
    const noise = toFlat(g.normal([N]))
    const y = x.map((v, i) => truth(v) + NOISE * noise[i])
    const fits = Array.from({ length: B_MAX }, () => {
      // A bootstrap sample of size m, drawn with replacement.
      const idx = toFlat(g.uniform([m])).map((u) => Math.floor(u * N))
      return tree.fit({ x: idx.map((i) => [x[i]]), y: idx.map((i) => y[i]) })
    })
    preds.push(fits.map((f) => toFlat(f.predict(testRows))))
    if (r === 0) {
      const gridRows = GRID.map((v) => [v])
      treeCurves = fits.map((f) => toFlat(f.predict(gridRows)))
      firstData = { x, y }
    }
    progress((r + 1) / REPLICATES)
  }

  // Variance across replicates of the average of the first B trees, averaged over test points.
  const empirical = Array.from({ length: B_MAX }, (_, k) => {
    let total = 0
    TEST.forEach((_, ti) => {
      const means = preds.map((p) => {
        let s = 0
        for (let j = 0; j <= k; j++) s += p[j][ti]
        return s / (k + 1)
      })
      const mu = means.reduce((a, v) => a + v, 0) / REPLICATES
      total += means.reduce((a, v) => a + (v - mu) ** 2, 0) / (REPLICATES - 1)
    })
    return total / TEST.length
  })

  // σ²: variance of one tree. ρσ²: covariance of two different trees built from the same training set.
  let sigma2 = 0
  let cov = 0
  TEST.forEach((_, ti) => {
    let s1 = 0
    let s2 = 0
    let pair = 0
    for (const p of preds) {
      let s = 0
      let q = 0
      for (let k = 0; k < B_MAX; k++) {
        s += p[k][ti]
        q += p[k][ti] ** 2
      }
      s1 += s
      s2 += q
      pair += (s * s - q) / (B_MAX * (B_MAX - 1))
    }
    const mu = s1 / (REPLICATES * B_MAX)
    sigma2 += s2 / (REPLICATES * B_MAX) - mu * mu
    cov += pair / REPLICATES - mu * mu
  })
  sigma2 /= TEST.length
  cov /= TEST.length
  return { empirical, sigma2, rho: cov / sigma2, treeCurves, firstData }
}
