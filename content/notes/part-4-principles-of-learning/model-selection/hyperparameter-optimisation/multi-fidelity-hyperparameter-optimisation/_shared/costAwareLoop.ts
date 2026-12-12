/**
 * A cost-aware multi-fidelity Bayesian optimisation loop on Forrester's two fidelities, composed from engine calls: the
 * two-fidelity Gaussian process of `twoFidelityGp` with fixed kernels, and three acquisitions that weigh information
 * against the cost of each fidelity. Max-value entropy search per unit cost (Takeno et al. 2020) scores the full
 * fidelity with `tune.maxValueEntropySearch` over minima drawn by `tune.maxValueSamples`, and a cheap evaluation by
 * the information it carries about the minimum through its correlation r with the full fidelity; MF-GP-UCB (Kandasamy
 * et al. 2016) takes the tightest of the fidelities' lower bounds and moves to the full fidelity once the cheap one is
 * known to within γ; expected improvement per unit cost scales `tune.expectedImprovement` by |r| over the cost. The
 * initial design is one Latin hypercube (`random.permutation` and `random.uniform`) whose first points are evaluated
 * at both fidelities.
 */
import { ndtr, logNdtr } from 'omai-engine/numerics/special'
import { foldIn, permutation, uniform, type Key } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { expectedImprovement, maxValueEntropySearch, maxValueSamples, type GpHyperparameters } from 'omai-engine/tune'
import { twoFidelityGp } from './twoFidelityGp'

export type CostAwareAcquisition = 'mf-mes' | 'mf-gp-ucb' | 'ei-per-cost'

/** One state of the loop: the evaluations so far, the model and acquisitions on the grid, and the next choice. */
export interface CostAwareState {
  readonly x: number[]
  readonly y: number[]
  readonly fidelity: number[]
  readonly cost: number
  readonly meanLow: number[]
  readonly meanHigh: number[]
  readonly sdHigh: number[]
  readonly acqLow: number[]
  readonly acqHigh: number[]
  readonly rho: number
  readonly next: number
  readonly nextIndex: number
  readonly nextFidelity: 0 | 1
  readonly best: number
  readonly bestX: number
}

const NODES = Array.from({ length: 321 }, (_, k) => -8 + k * 0.05)
const PDF = NODES.map((u) => Math.exp(-0.5 * u * u) / Math.sqrt(2 * Math.PI))
/** Trapezoid weights of the standard normal on the nodes. */
const WEIGHTS = NODES.map((_, k) => (k === 0 || k === NODES.length - 1 ? 0.025 : 0.05) * PDF[k])

/**
 * The information a cheap evaluation carries about the minimum f* (Takeno et al. 2020, eq. 7), averaged over the
 * sampled minima: for γ = (μ_hi − f*)/σ_hi and correlation r between the fidelities,
 * r²γφ(γ)/(2Φ(γ)) − log Φ(γ) + E[Φ(η) log Φ(η)]/Φ(γ), η = (γ − r u)/√(1 − r²), u standard normal (by quadrature).
 */
function cheapInformation(gammas: readonly (readonly number[])[], r: readonly number[]): number[] {
  const S = gammas[0]?.length ?? 0
  const K = NODES.length
  // Every point, sampled minimum and node in one call of Φ and one of log Φ.
  const logPhi = toFlat(logNdtr(gammas.flat()))
  const etas = new Float64Array(gammas.length * S * K)
  gammas.forEach((row, i) => {
    const r2 = Math.min(1, r[i] * r[i])
    const w = Math.sqrt(Math.max(1e-300, 1 - r2))
    row.forEach((g, s) => {
      for (let k = 0; k < K; k++) etas[(i * S + s) * K + k] = (g - r[i] * NODES[k]) / w
    })
  })
  const p = toFlat(ndtr(etas))
  return gammas.map((row, i) => {
    const r2 = Math.min(1, r[i] * r[i])
    let total = 0
    row.forEach((g, s) => {
      const lp = logPhi[i * S + s]
      const ratio = Math.exp(-0.5 * g * g - lp) / Math.sqrt(2 * Math.PI)
      let tail = 0
      if (r2 < 1 - 1e-12) {
        let acc = 0
        for (let k = 0; k < K; k++) {
          const v = p[(i * S + s) * K + k]
          if (v > 0) acc += WEIGHTS[k] * v * Math.log(v)
        }
        tail = acc / Math.exp(lp)
      }
      total += Math.max(0, (r2 * g * ratio) / 2 - lp + tail)
    })
    return S > 0 ? total / S : 0
  })
}

/** Fixed kernels on [0, 1] for targets scaled by their sd: the cheap function, and a smooth, small discrepancy. */
const KERNELS: [GpHyperparameters, GpHyperparameters] = [
  { lengthScales: [0.15], kernelScale: 1, noise: 1e-6 },
  { lengthScales: [1], kernelScale: 0.1, noise: 1e-6 },
]

/**
 * Run the loop for `steps` evaluations after the design: `counts` cheap and full evaluations first (nested points of
 * one Latin hypercube), then one evaluation per step at the grid point and fidelity the acquisition scores highest. A
 * generator: it yields the fraction done after each step (for `useJob`) and returns the grid and every state.
 */
export function* costAwareRun(options: {
  readonly objective: (x: number, fidelity: 0 | 1) => number
  readonly acquisition: CostAwareAcquisition
  readonly costs: readonly [number, number]
  readonly steps: number
  readonly key: Key
  readonly counts?: readonly [number, number]
  readonly grid?: number
  readonly beta?: number
  readonly maxValues?: number
}): Generator<number, { grid: number[]; states: CostAwareState[] }, undefined> {
  const { objective, acquisition, costs, steps, key, counts = [8, 4], beta = 4, maxValues = 10 } = options
  const m = options.grid ?? 101
  const grid = Array.from({ length: m }, (_, i) => i / (m - 1))
  const rows = grid.map((x) => [x])

  const choose = (
    x: number[],
    y: number[],
    z: number[],
    k: Key,
  ): Omit<CostAwareState, 'x' | 'y' | 'fidelity' | 'cost'> => {
    let bestIndex = -1
    z.forEach((f, i) => {
      if (f === 1 && (bestIndex < 0 || y[i] < y[bestIndex])) bestIndex = i
    })
    const best = bestIndex < 0 ? NaN : y[bestIndex]
    const average = y.reduce((a, v) => a + v, 0) / y.length
    const variance = y.reduce((a, v) => a + (v - average) ** 2, 0) / y.length
    const scale = variance > 0 ? Math.sqrt(variance) : 1
    const pick = (f: number) => z.flatMap((v, i) => (v === f ? [i] : []))
    const [lo, hi] = [pick(0), pick(1)]
    const gp = twoFidelityGp(
      { x: lo.map((i) => [x[i]]), y: lo.map((i) => y[i] / scale) },
      { x: hi.map((i) => [x[i]]), y: hi.map((i) => y[i] / scale) },
      { kernels: KERNELS },
    )
    const p0 = gp.predict(rows, 0)
    const p1 = gp.predict(rows, 1)
    const cross = gp.crossCovariance(rows)
    const means = [p0.mean.map((v) => v * scale), p1.mean.map((v) => v * scale)]
    const sds = [p0.std.map((v) => v * scale), p1.std.map((v) => v * scale)]
    // The correlation of the two fidelities at each point.
    const corr = cross.map((c, i) => {
      const den = p0.std[i] * p1.std[i]
      return den > 0 ? Math.max(-1, Math.min(1, c / den)) : 0
    })
    const scores = [new Array<number>(m).fill(0), new Array<number>(m).fill(0)]
    let nextIndex = 0
    let nextFidelity: 0 | 1 = 1
    if (acquisition === 'mf-gp-ucb') {
      const w = Math.sqrt(beta)
      const zeta = Math.max(...means[0].map((v, i) => Math.abs(v - means[1][i])))
      for (let i = 0; i < m; i++) {
        scores[0][i] = -(means[0][i] - w * sds[0][i] - zeta)
        scores[1][i] = -(means[1][i] - w * sds[1][i])
      }
      const combined = scores[0].map((v, i) => Math.min(v, scores[1][i]))
      for (let i = 1; i < m; i++) if (combined[i] > combined[nextIndex]) nextIndex = i
      nextFidelity = w * sds[0][nextIndex] >= 0.1 * scale ? 0 : 1
    } else {
      if (acquisition === 'mf-mes') {
        const samples = maxValueSamples(means[1], sds[1], {
          count: maxValues,
          key: foldIn(k, 0),
          ...(bestIndex < 0 ? {} : { best }),
        })
        scores[1] = Array.from(toFlat(maxValueEntropySearch(means[1], sds[1], { samples })))
        const live = grid.flatMap((_, i) => (sds[1][i] > 0 && sds[0][i] > 0 ? [i] : []))
        const info = cheapInformation(
          live.map((i) => samples.map((s) => (means[1][i] - s) / sds[1][i])),
          live.map((i) => corr[i]),
        )
        live.forEach((i, j) => (scores[0][i] = info[j]))
        for (let i = 0; i < m; i++) {
          scores[0][i] /= costs[0]
          scores[1][i] /= costs[1]
        }
      } else {
        const incumbent = bestIndex < 0 ? Math.min(...means[1]) : best
        const ei = toFlat(expectedImprovement(means[1], sds[1], incumbent))
        for (let i = 0; i < m; i++) {
          scores[0][i] = (ei[i] * Math.abs(corr[i])) / costs[0]
          scores[1][i] = ei[i] / costs[1]
        }
      }
      let top = -Infinity
      for (const f of [0, 1] as const)
        for (let i = 0; i < m; i++)
          if (scores[f][i] > top) {
            top = scores[f][i]
            nextIndex = i
            nextFidelity = f
          }
    }
    return {
      meanLow: means[0],
      meanHigh: means[1],
      sdHigh: sds[1],
      acqLow: scores[0],
      acqHigh: scores[1],
      rho: gp.rho,
      next: grid[nextIndex],
      nextIndex,
      nextFidelity,
      best,
      bestX: bestIndex < 0 ? NaN : x[bestIndex],
    }
  }

  // The design: one Latin hypercube of max(counts) points; the first counts[f] are evaluated at fidelity f.
  const size = Math.max(...counts)
  const order = toFlat(permutation(foldIn(key, 0), size))
  const jitter = toFlat(uniform(foldIn(key, 1), [size]))
  const design = Array.from({ length: size }, (_, i) => (order[i] + jitter[i]) / size)
  const x: number[] = []
  const y: number[] = []
  const z: number[] = []
  let cost = 0
  for (const f of [0, 1] as const)
    for (let i = 0; i < counts[f]; i++) {
      x.push(design[i])
      y.push(objective(design[i], f))
      z.push(f)
      cost += costs[f]
    }
  const states: CostAwareState[] = [
    { x: [...x], y: [...y], fidelity: [...z], cost, ...choose(x, y, z, foldIn(key, 2)) },
  ]
  for (let t = 1; t <= steps; t++) {
    const last = states[states.length - 1]
    x.push(last.next)
    y.push(objective(last.next, last.nextFidelity))
    z.push(last.nextFidelity)
    cost += costs[last.nextFidelity]
    states.push({ x: [...x], y: [...y], fidelity: [...z], cost, ...choose(x, y, z, foldIn(key, 2 + t)) })
    yield t / steps
  }
  return { grid, states }
}
