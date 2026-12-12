/**
 * The solver comparison of the higher-order samplers figure, in the site's stage worker: omai-engine's
 * `sampleDiffusion` with the methods 'euler', 'ddim', 'heun' and 'dpm2' on the 2-D mixture `MIXTURE_2D`, whose exact
 * score (`gaussianMixtureTruth`) stands in for a perfectly trained network, so every error is the solver's. All runs
 * share one key, hence one starting noise, and each is compared point by point with a 512-step Heun reference from the
 * same start.
 */
import { keyFromPath } from 'omai-engine/random'
import {
  edmSchedule,
  linearSchedule,
  type NoiseSchedule,
  sampleDiffusion,
  type SamplerMethod,
  type TimeSpacing,
} from 'omai-engine/stochastic'
import { toArray } from 'omai-engine/tensor'
import { MIXTURE_2D } from './exact-flows'

export type StudySchedule = 'vp' | 'edm'
export type StudyMethod = Extract<SamplerMethod, 'euler' | 'ddim' | 'heun' | 'dpm2'>
export const STUDY_METHODS: StudyMethod[] = ['euler', 'ddim', 'heun', 'dpm2']

/** Network-evaluation budgets: a first-order method takes that many steps, a second-order one half as many. */
export const BUDGETS = [2, 4, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64]

export interface StudyInput {
  readonly schedule: StudySchedule
  readonly spacing: TimeSpacing
}

/** Per method: the network evaluations actually used, the RMS error to the reference and the final points per budget. */
export interface StudyResult {
  readonly reference: number[][]
  readonly runs: Record<
    StudyMethod,
    { readonly nfe: number[]; readonly error: number[]; readonly points: number[][][] }
  >
}

const POINTS = 200

function scheduleOf(name: StudySchedule): NoiseSchedule {
  return name === 'edm' ? edmSchedule() : linearSchedule()
}

/** Sample with one method and step count from the shared start. */
function finalPoints(schedule: NoiseSchedule, method: SamplerMethod, steps: number, spacing: TimeSpacing): number[][] {
  const { x } = sampleDiffusion(
    { schedule, model: MIXTURE_2D.model(schedule, 'epsilon'), shape: [POINTS, 2], steps, method, spacing },
    keyFromPath(0, 41),
  )
  return toArray(x) as number[][]
}

/**
 * Run every method at every budget.
 *
 * @param input - The schedule and the spacing of the sampler's noise levels.
 * @param progress - Reports the fraction done.
 * @returns The reference and the runs.
 */
export function compareSolvers(input: StudyInput, progress: (fraction: number) => void): StudyResult {
  const schedule = scheduleOf(input.schedule)
  const reference = finalPoints(schedule, 'heun', 512, input.spacing)
  const rms = (pts: number[][]) =>
    Math.sqrt(
      pts.reduce(
        (s, p, i) => s + ((p[0] ?? 0) - (reference[i]?.[0] ?? 0)) ** 2 + ((p[1] ?? 0) - (reference[i]?.[1] ?? 0)) ** 2,
        0,
      ) / pts.length,
    )
  const runs = {} as Record<StudyMethod, { nfe: number[]; error: number[]; points: number[][][] }>
  STUDY_METHODS.forEach((method, m) => {
    const second = method === 'heun' || method === 'dpm2'
    const run = { nfe: [] as number[], error: [] as number[], points: [] as number[][][] }
    for (const budget of BUDGETS) {
      const steps = second ? budget / 2 : budget
      const pts = finalPoints(schedule, method, steps, input.spacing)
      // A second-order step costs two evaluations, except the last one to zero noise, which costs one.
      run.nfe.push(second ? 2 * steps - 1 : steps)
      run.error.push(rms(pts))
      run.points.push(pts)
    }
    runs[method] = run
    progress((m + 1) / STUDY_METHODS.length)
  })
  return { reference, runs }
}
