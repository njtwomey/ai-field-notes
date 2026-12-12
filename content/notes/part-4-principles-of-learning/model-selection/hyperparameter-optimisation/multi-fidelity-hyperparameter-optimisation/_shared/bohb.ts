/**
 * BOHB (Falkner, Klein and Hutter 2018) against Hyperband and random search on seeded learning curves over a search
 * space, composed from engine calls. The test bed is a family of learning curves indexed by the points u of the unit
 * cube [0, 1]^d: the final loss at the maximum budget R is F(u) = 0.05 + 0.25 q(u), a weighted bowl
 * q(u) = Σⱼ wⱼ sin²(π(uⱼ − cⱼ)/2) / Σⱼ wⱼ with its minimum 0.05 at a drawn centre c; the loss at the minimum budget is
 * 0.6 + 0.4 m(u), m mixing q with a second bowl by the crossing κ, and each curve is a power law through both. BOHB runs
 * Hyperband's brackets (`tune.hyperbandSchedule`, each bracket by `tune.simulateSchedule`) and draws each bracket's
 * configurations at random with probability ρ and otherwise by TPE on the results of the largest budget with at least
 * d + 3 of them: Parzen estimators of the best 15% and the rest (`tune.parzenEstimator`), 64 candidates from the good
 * one (`tune.parzenSample`), the candidate with the largest log density ratio (`tune.tpeAcquisition`).
 */
import { real, dict } from 'omai-engine/space'
import { foldIn, normal, uniform, type Key } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { runAlgorithm } from 'omai-engine/trace'
import {
  hyperbandSchedule,
  leavesOfSpace,
  parzenEstimator,
  parzenSample,
  simulateSchedule,
  tpeAcquisition,
  type HalvingBracket,
  type SimulatedEvaluation,
  type SynchronousSchedule,
} from 'omai-engine/tune'

/** A weighted bowl on the unit cube, 0 at its centre and at most 1. */
function bowl(u: readonly number[], c: ArrayLike<number>, w: ArrayLike<number>): number {
  let num = 0
  let den = 0
  for (let j = 0; j < u.length; j++) {
    num += w[j] * Math.sin((Math.PI * (u[j] - c[j])) / 2) ** 2
    den += w[j]
  }
  return num / den
}

/** Learning curves over the unit cube [0, 1]^d with a known final loss (see the file comment). */
export interface CurveSurface {
  readonly d: number
  /** The observed loss of a point after a budget: the clean loss plus noise from `key`. */
  readonly at: (u: readonly number[], budget: number, key: Key) => number
  /** The noise-free loss at the maximum budget, F(u). */
  readonly final: (u: readonly number[]) => number
}

/** A seeded learning-curve surface on [0, 1]^d (power laws from budget `minBudget` to `maxBudget`). */
export function learningCurveSurface(
  key: Key,
  options: {
    readonly d: number
    readonly crossing: number
    readonly noise: number
    readonly minBudget?: number
    readonly maxBudget: number
  },
): CurveSurface {
  const { d, crossing, noise, minBudget: r = 1, maxBudget: R } = options
  const draw = (k: number, low = 0, span = 1) => Array.from(toFlat(uniform(foldIn(key, k), [d])), (v) => low + span * v)
  const centre = draw(0)
  const weights = draw(1, 0.25, 0.75)
  const startCentre = draw(2)
  const startWeights = draw(3, 0.25, 0.75)
  const rateCentre = draw(4)
  const rateWeights = draw(5, 0.25, 0.75)
  const rho = 1 - 2 * crossing
  const clean = (u: readonly number[], budget: number) => {
    const q = bowl(u, centre, weights)
    const p = bowl(u, startCentre, startWeights)
    const mix = rho >= 0 ? rho * q + (1 - rho) * p : -rho * (1 - q) + (1 + rho) * p
    const end = 0.05 + 0.25 * q
    const start = 0.6 + 0.4 * mix
    const c = 0.5 + 0.7 * bowl(u, rateCentre, rateWeights)
    const b = (start - end) / (r ** -c - R ** -c)
    return end - b * R ** -c + b * budget ** -c
  }
  return {
    d,
    at: (u, budget, k) => clean(u, budget) + (noise > 0 ? noise * toFlat(normal(k, [1]))[0] : 0),
    final: (u) => 0.05 + 0.25 * bowl(u, centre, weights),
  }
}

/** Hyperband's brackets for R and η, repeated `passes` times one after another. */
export function hyperbandPasses(maxBudget: number, eta: number, passes: number): HalvingBracket[] {
  const one = hyperbandSchedule({ maxResource: maxBudget, reductionFactor: eta }).brackets
  return Array.from({ length: passes }, () => one).flat()
}

/** One point of a run's progress: the budget spent so far and the true final loss of the configuration it returns. */
export type ProgressPoint = readonly [spent: number, final: number]

/** What one BOHB (or Hyperband) run reports. */
export interface BohbRun {
  readonly progress: ProgressPoint[]
  /** Before each bracket draws: the budget spent and the budget the model is fitted to (null: no model yet). */
  readonly modelBudgets: { spent: number; budget: number | null }[]
  readonly drawnRandom: number
  readonly drawn: number
}

/**
 * BOHB over Hyperband's brackets: each bracket draws its configurations (random with probability `rho`, else TPE on
 * the largest budget with at least d + 3 results), then runs successive halving on them in simulated time. With rho = 1
 * it is Hyperband. The returned configuration is the one with the lowest loss seen (ties: the larger budget).
 */
export function bohbRun(
  surface: CurveSurface,
  brackets: readonly HalvingBracket[],
  options: { readonly rho: number; readonly key: Key; readonly eta: number; readonly maxBudget: number },
): BohbRun {
  const { d } = surface
  const leaves = leavesOfSpace(dict(Object.fromEntries(Array.from({ length: d }, (_, j) => [`x${j + 1}`, real(0, 1)]))))
  const minPoints = d + 1
  const points: number[][] = []
  const evaluations: { config: number; budget: number; loss: number }[] = []
  const progress: ProgressPoint[] = []
  const modelBudgets: { spent: number; budget: number | null }[] = []
  let drawnRandom = 0
  let spent = 0
  let incumbent: { loss: number; budget: number; config: number } | undefined
  brackets.forEach((bracket, b) => {
    const bk = foldIn(options.key, b)
    // The model: the largest budget with at least N_min + 2 results, split into its best 15% and the rest.
    const byBudget = new Map<number, typeof evaluations>()
    for (const e of evaluations) byBudget.set(e.budget, [...(byBudget.get(e.budget) ?? []), e])
    const ready = [...byBudget.keys()].filter((r) => (byBudget.get(r)?.length ?? 0) >= minPoints + 2)
    const modelBudget = ready.length > 0 ? Math.max(...ready) : null
    modelBudgets.push({ spent, budget: modelBudget })
    const n0 = bracket.rungs[0].nConfigs
    const coin = toFlat(uniform(foldIn(bk, 0), [n0]))
    const randomPoints = toFlat(uniform(foldIn(bk, 1), [n0, d]))
    const first = points.length
    const fromModel: number[] = []
    for (let i = 0; i < n0; i++) {
      if (modelBudget === null || coin[i] < options.rho) {
        points.push(Array.from(randomPoints).slice(i * d, i * d + d))
        drawnRandom += 1
      } else {
        points.push([])
        fromModel.push(first + i)
      }
    }
    if (modelBudget !== null && fromModel.length > 0) {
      const ranked = [...(byBudget.get(modelBudget) ?? [])].sort((p, q) => p.loss - q.loss || p.config - q.config)
      const N = ranked.length
      const nGood = Math.max(minPoints, Math.floor(0.15 * N + 1e-12))
      const nBad = Math.max(minPoints, N - nGood)
      const good = parzenEstimator(
        leaves,
        ranked.slice(0, nGood).map((e) => points[e.config]),
      )
      const bad = parzenEstimator(
        leaves,
        ranked.slice(N - nBad).map((e) => points[e.config]),
      )
      // 64 candidates per configuration from the good density, all scored in one call.
      const K = 64
      const candidates = parzenSample(good, foldIn(bk, 2), K * fromModel.length)
      const scores = tpeAcquisition(good, bad, candidates)
      fromModel.forEach((c, j) => {
        let best = j * K
        for (let k = j * K + 1; k < (j + 1) * K; k++) if (scores[k] > scores[best]) best = k
        points[c] = candidates[best]
      })
    }
    // Successive halving on the bracket's configurations, one worker, each evaluation's noise keyed by (config, budget).
    const schedule: SynchronousSchedule = {
      kind: 'successiveHalving',
      reductionFactor: options.eta,
      minResource: bracket.rungs[0].resource,
      maxResource: options.maxBudget,
      brackets: [{ bracket: 0, rungs: bracket.rungs }],
      repeat: false,
    }
    const curve = (config: number, budget: number) =>
      surface.at(
        points[first + config],
        budget,
        foldIn(foldIn(foldIn(options.key, 1_000_000), first + config), Math.round(budget * 1e6)),
      )
    const end = runAlgorithm(simulateSchedule(curve, schedule, { maxConfigs: n0 }), {
      maxSteps: 4 * n0 * bracket.rungs.length + 8,
    }).state
    for (const e of end.evaluations as readonly SimulatedEvaluation[]) {
      const config = first + e.config
      evaluations.push({ config, budget: e.budget, loss: e.loss })
      spent += e.end - e.start
      if (
        incumbent === undefined ||
        e.loss < incumbent.loss ||
        (e.loss === incumbent.loss && e.budget > incumbent.budget)
      )
        incumbent = { loss: e.loss, budget: e.budget, config }
      progress.push([spent, surface.final(points[incumbent.config])])
    }
  })
  return { progress, modelBudgets, drawnRandom, drawn: points.length }
}

/** Random search: configurations drawn uniformly, each trained to R; it keeps the lowest observed loss. */
export function randomSearchRun(surface: CurveSurface, total: number, maxBudget: number, key: Key): ProgressPoint[] {
  const count = Math.floor(total / maxBudget)
  const u = toFlat(uniform(foldIn(key, 0), [Math.max(count, 1), surface.d]))
  const out: ProgressPoint[] = []
  let bestSeen = Infinity
  let bestFinal = NaN
  for (let i = 0; i < count; i++) {
    const point = Array.from(u).slice(i * surface.d, (i + 1) * surface.d)
    const seen = surface.at(point, maxBudget, foldIn(foldIn(key, 1), i))
    if (seen < bestSeen) {
      bestSeen = seen
      bestFinal = surface.final(point)
    }
    out.push([(i + 1) * maxBudget, bestFinal])
  }
  return out
}

/** The value of a step function of budget at b: the last (budget, value) pair at or before b, NaN before the first. */
export function stepAt(curve: readonly ProgressPoint[], b: number) {
  let v = NaN
  for (const [at, value] of curve) {
    if (at > b) break
    v = value
  }
  return v
}
