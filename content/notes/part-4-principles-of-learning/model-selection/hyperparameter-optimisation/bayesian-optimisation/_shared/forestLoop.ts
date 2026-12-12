import { randomForestRegressor } from 'omai-engine/ensembles'
import { ndtr } from 'omai-engine/numerics/special'
import { foldIn, scrambledSobol, uniform, type Key } from 'omai-engine/random'
import { argmax, toFlat } from 'omai-engine/tensor'
import type { Algorithm } from 'omai-engine/trace'
import { predictTree } from 'omai-engine/trees'
import { expectedImprovement, fitGpSurrogate } from 'omai-engine/tune'

export type Surrogate = 'random-forest' | 'gp'

/** A state of {@link smacAlgorithm}. */
export type SmacState = {
  readonly t: number
  readonly x: readonly number[]
  readonly y: readonly number[]
  /** The surrogate's mean and standard deviation on the grid (of ln y when the cost is modelled on a log scale). */
  readonly mean: readonly number[]
  readonly sd: readonly number[]
  /** Each tree's prediction on the grid, [B, m] (forest only). */
  readonly treePredictions: readonly (readonly number[])[] | null
  readonly acquisition: readonly number[]
  readonly next: number
  readonly nextIndex: number
  /** Whether the next point is a random one (every k-th choice). */
  readonly random: boolean
  readonly best: number
  readonly bestX: number
  readonly evaluations: number
}

export type SmacOptions = {
  readonly init: number | readonly number[]
  readonly grid: readonly number[]
  readonly surrogate: Surrogate
  readonly trees: number
  /** Every k-th choice is a uniformly random grid point (0: never). */
  readonly interleaveRandom: number
  /** Model ln y and score by the log-normal expected improvement of y itself. */
  readonly logCost: boolean
}

/** Moments of a surrogate on the grid: a random forest's tree mean and spread, or a fitted Gaussian process. */
export function surrogateMoments(
  x: readonly number[],
  z: readonly number[],
  grid: readonly number[],
  options: { readonly surrogate: Surrogate; readonly trees: number; readonly key: Key },
) {
  const rows = grid.map((g) => [g])
  if (options.surrogate === 'gp') {
    const p = fitGpSurrogate(
      x.map((u) => [u]),
      z,
    ).predict(rows)
    return { mean: p.mean, sd: p.std, trees: null }
  }
  const forest = randomForestRegressor({ nEstimators: options.trees }).fit(
    { x: x.map((u) => [u]), y: [...z] },
    { key: options.key },
  )
  const trees = forest.params.trees.map((tree) => toFlat(predictTree(tree, rows)))
  const B = trees.length
  const mean = grid.map((_, i) => trees.reduce((a, row) => a + row[i], 0) / B)
  const sd = grid.map((_, i) => Math.sqrt(trees.reduce((a, row) => a + (row[i] - mean[i]) ** 2, 0) / B))
  return { mean, sd, trees }
}

/**
 * The log-normal expected improvement of a positive cost whose logarithm has posterior N(m, s²), over the incumbent
 * cost b: E[max(b − e^Z, 0)] = b Φ(v) − e^(m + s²/2) Φ(v − s), v = (ln b − m)/s (Hutter, Hoos and Leyton-Brown, 2011).
 */
export function logNormalImprovement(mean: readonly number[], sd: readonly number[], best: number): number[] {
  const lb = Math.log(best)
  const s = sd.map((v) => Math.max(v, 1e-300))
  const v = mean.map((m, i) => (lb - m) / s[i])
  const a = toFlat(ndtr(v))
  const b = toFlat(ndtr(v.map((w, i) => w - s[i])))
  return mean.map((m, i) => Math.max(best * a[i] - Math.exp(m + (s[i] * s[i]) / 2) * b[i], 0))
}

/**
 * SMAC's loop on one dimension (Hutter, Hoos and Leyton-Brown, 2011), composed for the figure from omai's random
 * forest, Gaussian-process surrogate and expected improvement: fit the surrogate to the evaluations (or to their
 * logarithms), score expected improvement on the grid (log-normal with a log cost) and take its maximum, except that
 * every k-th choice is a uniformly random grid point.
 */
export function smacAlgorithm(cost: (x: number) => number, options: SmacOptions): Algorithm<SmacState> {
  const { grid, surrogate, trees, interleaveRandom, logCost } = options
  const propose = (t: number, x: number[], y: number[], key: Key): SmacState => {
    const z = logCost ? y.map(Math.log) : y
    const m = surrogateMoments(x, z, grid, { surrogate, trees, key: foldIn(key, 0) })
    const bestIndex = y.reduce((b, v, i) => (v < y[b] ? i : b), 0)
    const best = y[bestIndex]
    const acquisition = logCost
      ? logNormalImprovement(m.mean, m.sd, best)
      : toFlat(expectedImprovement(m.mean, m.sd, best))
    const random = interleaveRandom > 0 && (t + 1) % interleaveRandom === 0
    const nextIndex = random
      ? Math.min(grid.length - 1, Math.floor((toFlat(uniform(foldIn(key, 1), [1]))[0] ?? 0) * grid.length))
      : toFlat(argmax(acquisition))[0]
    return {
      t,
      x,
      y,
      mean: m.mean,
      sd: m.sd,
      treePredictions: m.trees,
      acquisition,
      next: grid[nextIndex],
      nextIndex,
      random,
      best,
      bestX: x[bestIndex],
      evaluations: y.length,
    }
  }
  return {
    name: 'smac',
    config: { surrogate, trees, interleaveRandom, logCost },
    init: (key) => {
      const x =
        typeof options.init === 'number' ? toFlat(scrambledSobol(foldIn(key, 0), options.init, 1)) : [...options.init]
      return propose(0, x, x.map(cost), foldIn(key, 1))
    },
    step: (s, ctx) => propose(s.t + 1, [...s.x, s.next], [...s.y, cost(s.next)], ctx.key),
  }
}
