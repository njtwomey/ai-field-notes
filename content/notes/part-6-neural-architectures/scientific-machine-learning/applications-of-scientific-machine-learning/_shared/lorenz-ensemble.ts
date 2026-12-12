/**
 * An ensemble forecast of the Lorenz system, the toy atmosphere of the machine-learning weather forecasting note.
 *
 * Members start from one analysis state on the attractor plus independent Gaussian errors of standard deviation
 * `spread` in each coordinate and are integrated with omai-engine's `solveIvp` (fixed-step RK4). Each member in turn
 * plays the truth; the forecast errors are averaged over these choices, so one ensemble gives smooth error curves:
 * - the mean of the other members against the truth: the forecast that minimises expected squared error;
 * - one other member against the truth: a sharp forecast that looks like a real state.
 */

import { solveIvp } from 'omai-engine/dynamics/ode'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'

const SIGMA = 10
const RHO = 28
const BETA = 8 / 3
const STEP = 0.01

/** The Lorenz field written on plain numbers and wrapped as a tensor field (several times faster than tensor ops). */
const lorenz = (_t: number, y: Value): Value => {
  const [x, v, z] = toFlat(y)
  return tensor([SIGMA * (v - x), x * (RHO - z) - v, x * v - BETA * z])
}

function integrate(start: readonly number[], horizon: number, every: number): number[][] {
  const steps = Math.round(horizon / STEP)
  const sol = solveIvp(lorenz, [0, horizon], [...start], { method: 'RK4', dt: STEP, maxSteps: steps + 2 })
  const all = toArray(sol.y) as number[][]
  return all.filter((_, i) => i % every === 0)
}

/** A state on the attractor: 20 time units from (1, 1, 1). */
const ANALYSIS: number[] = integrate([1, 1, 1], 20, 2000).at(-1) ?? [1, 1, 1]

export interface EnsembleInput {
  readonly members: number
  /** Standard deviation of the initial error in each coordinate. */
  readonly spread: number
  readonly seed: number
  /** Forecast length in Lorenz time units. */
  readonly horizon: number
}

export interface EnsembleRun {
  readonly times: number[]
  /** x(t) of each member, [members][times]. */
  readonly x: number[][]
  /** x(t) of the ensemble mean. */
  readonly meanX: number[]
  /** Root-mean-square error (over x, y, z and over the choice of truth) of the mean of the other members. */
  readonly meanError: number[]
  /** The same for a single other member. */
  readonly memberError: number[]
  /** Standard deviation of x across the members. */
  readonly spreadX: number[]
}

/** Integrate the ensemble and its error statistics, saved every 0.05 time units. */
export function lorenzEnsemble({ members, spread, seed, horizon }: EnsembleInput): EnsembleRun {
  const every = 5
  const runs = Array.from({ length: members }, (_, m) => {
    const g = new Generator(keyFromPath(seed, m))
    const start = ANALYSIS.map((v) => v + spread * item(g.normal([])))
    return integrate(start, horizon, every)
  })
  const nt = runs[0]?.length ?? 0
  const times = Array.from({ length: nt }, (_, i) => i * every * STEP)
  const x = runs.map((r) => r.map((s) => s[0] ?? 0))
  const meanX: number[] = []
  const meanError: number[] = []
  const memberError: number[] = []
  const spreadX: number[] = []
  for (let i = 0; i < nt; i++) {
    const states = runs.map((r) => r[i] ?? [0, 0, 0])
    const total = [0, 1, 2].map((c) => states.reduce((s, v) => s + (v[c] ?? 0), 0))
    const mx = (total[0] ?? 0) / members
    meanX.push(mx)
    spreadX.push(Math.sqrt(states.reduce((s, v) => s + ((v[0] ?? 0) - mx) ** 2, 0) / Math.max(1, members - 1)))
    let seMean = 0
    let seMember = 0
    states.forEach((truth, m) => {
      const other = states[(m + 1) % members] ?? truth
      for (let c = 0; c < 3; c++) {
        const t = truth[c] ?? 0
        const looMean = ((total[c] ?? 0) - t) / (members - 1)
        seMean += (looMean - t) ** 2
        seMember += ((other[c] ?? 0) - t) ** 2
      }
    })
    meanError.push(Math.sqrt(seMean / (3 * members)))
    memberError.push(Math.sqrt(seMember / (3 * members)))
  }
  return { times, x, meanX, meanError, memberError, spreadX }
}
