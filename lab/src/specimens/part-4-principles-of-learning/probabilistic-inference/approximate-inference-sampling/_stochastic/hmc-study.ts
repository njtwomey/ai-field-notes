/**
 * The HMC specimens' computations, run in `hmc.worker.ts`: forty HMC transitions with their leapfrog trajectories
 * (omai-engine/sampling `hmcKernel` with `recordTrajectory`) from a start, and four chains each of random-walk
 * Metropolis, MALA and HMC (`sampleChains`) with the bulk ESS and rank R̂ of each coordinate, the acceptance rate and
 * the divergences. Points cross back as constrained coordinates: (v, x) on the funnels, (x, y) on the banana.
 */
import { foldIn, keyFromPath } from 'omai-engine/random'
import {
  banana,
  constrainChains,
  ess,
  hmcKernel,
  malaKernel,
  nealsFunnel,
  parameterDraws,
  randomWalkMetropolis,
  rhat,
  sampleChains,
  type LogDensity,
  type MCMCKernel,
  type MCMCState,
} from 'omai-engine/sampling'
import { toFlat } from 'omai-engine/tensor'

export type TargetKey = 'centred funnel' | 'non-centred funnel' | 'hard banana'

/** Haario's banana with curvature 2 and unit scale: x ~ N(0, 1), y | x ~ N(2x² − 2, 1). */
export const BANANA = { curvature: 2, scale: 1 }

const TARGETS: Record<TargetKey, LogDensity> = {
  // Neal's funnel in two coordinates, v ~ N(0, 3²) and x | v ~ N(0, e^v); the non-centred form samples two standard
  // normals and constrains them to (v, x).
  'centred funnel': nealsFunnel(2),
  'non-centred funnel': nealsFunnel(2, { nonCentred: true }),
  'hard banana': banana(BANANA),
}

/** The sampler's target. */
export const targetOf = (key: TargetKey): LogDensity => TARGETS[key]

export const ITERATIONS = 40

export type TrajectoryInput = {
  kind: 'trajectories'
  target: TargetKey
  eps: number
  L: number
  /** The start in constrained coordinates. */
  start: readonly number[]
}

export type Iteration = {
  /** The leapfrog positions, constrained, flat pairs (the start first; fewer when the integration stopped early). */
  points: number[]
  /** H − H₀ at each leapfrog point. */
  dH: number[]
  energyError: number
  divergent: boolean
  accepted: boolean
  /** The chain's state after the transition, constrained. */
  sample: number[]
}

/** Forty HMC transitions from a start, each with its trajectory. */
export function trajectories(input: TrajectoryInput): Iteration[] {
  const t = targetOf(input.target)
  const kernel = hmcKernel(t, { stepSize: input.eps, numIntegrationSteps: input.L, recordTrajectory: true })
  let state = kernel.init(t.unconstrain(input.start))
  const key = keyFromPath(0, 'showcase-hmc')
  const out: Iteration[] = []
  for (let i = 0; i < ITERATIONS; i++) {
    const tr = kernel.step(foldIn(key, i), state)
    const traj = tr.info.trajectory
    const pos = traj ? toFlat(traj.positions) : new Float64Array(0)
    const H = traj ? Array.from(toFlat(traj.energies)) : []
    const points: number[] = []
    for (let j = 0; j + 1 < pos.length; j += 2) points.push(...t.constrain([pos[j] ?? 0, pos[j + 1] ?? 0]))
    state = tr.state
    out.push({
      points,
      dH: H.map((h) => h - (H[0] ?? 0)),
      energyError: traj?.energyError ?? Number.NaN,
      divergent: tr.info.divergent === true,
      accepted: tr.info.accepted,
      sample: Array.from(t.constrain(state.position)),
    })
  }
  return out
}

export const SAMPLERS = ['random-walk MH', 'MALA', 'HMC'] as const
export const CHAINS = 4
export const DRAWS = 600
export const WARMUP = 100

export type CompareInput = { kind: 'compare'; target: TargetKey; eps: number; L: number }

export type CompareRow = {
  name: (typeof SAMPLERS)[number]
  /** Bulk ESS and rank R̂ of the first and second constrained coordinate. */
  essFirst: number
  essSecond: number
  rhatFirst: number
  rhatSecond: number
  /** Chain 1's draws of the first coordinate. */
  trace: number[]
  divergent: number
  /** The mean acceptance probability. */
  rate: number
}

/** Dispersed starts, constrained: across x and up v on the funnel, across x at y = 2 on the banana. */
function startOf(key: TargetKey, k: number): number[] {
  const across = 2 * Math.cos(k * 1.9)
  return key === 'hard banana' ? [across, 2] : [-1 + k, across]
}

const sum = (xs: ArrayLike<number>) => Array.from(xs).reduce((a, b) => a + b, 0)

/** Four chains of each sampler after warm-up, with their diagnostics. */
export function compare(input: CompareInput, progress?: (fraction: number) => void): CompareRow[] {
  const t = targetOf(input.target)
  const kernels: Record<(typeof SAMPLERS)[number], MCMCKernel<MCMCState>> = {
    'random-walk MH': randomWalkMetropolis(t, { scale: 1 }),
    MALA: malaKernel(t, { stepSize: 0.1 }),
    HMC: hmcKernel(t, { stepSize: input.eps, numIntegrationSteps: input.L }),
  }
  const init = Array.from({ length: CHAINS }, (_, k) => t.unconstrain(startOf(input.target, k)))
  return SAMPLERS.map((name, j) => {
    const raw = sampleChains(kernels[name], {
      key: keyFromPath(0, 'showcase-compare', j),
      numChains: CHAINS,
      numDraws: DRAWS,
      numWarmup: WARMUP,
      init,
    })
    const chains = constrainChains(raw, t)
    const first = parameterDraws(chains, 0)
    const second = parameterDraws(chains, 1)
    const firstFlat = toFlat(first)
    const row: CompareRow = {
      name,
      essFirst: ess(first),
      essSecond: ess(second),
      rhatFirst: rhat(first),
      rhatSecond: rhat(second),
      trace: Array.from(firstFlat.slice(0, DRAWS)),
      divergent: raw.stats.divergent ? sum(toFlat(raw.stats.divergent)) : 0,
      rate: raw.stats.acceptanceRate ? sum(toFlat(raw.stats.acceptanceRate)) / (CHAINS * DRAWS) : Number.NaN,
    }
    progress?.((j + 1) / SAMPLERS.length)
    return row
  })
}
