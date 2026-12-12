/**
 * The runs of the domain generalisation figure, for the site's stage worker: one linear fit per objective of
 * `invariance.ts` on the same two training environments, returned as plain arrays.
 */
import { environment, type Fit, fitInvariant, type Objective, OBJECTIVES, type Variant } from './invariance'

export interface InvarianceSettings {
  readonly variant: Variant
  /** The environment parameter s of the two training environments. */
  readonly environments: readonly number[]
  /** Samples per environment. */
  readonly n: number
  readonly steps: number
  readonly rate: number
  /** Penalty weights of IRM and V-REx, and the step size of group DRO's weights. */
  readonly irm: number
  readonly vrex: number
  readonly dro: number
  readonly seed: number
}

/** ERM, IRM, V-REx and group DRO fitted on the same samples, in the order of `OBJECTIVES`. */
export function invarianceRuns(
  input: InvarianceSettings,
  progress: (fraction: number) => void,
): (Fit & { objective: Objective })[] {
  const envs = input.environments.map((s, index) =>
    environment({ s, variant: input.variant, n: input.n, seed: input.seed, index }),
  )
  const weight: Record<Objective, number> = { erm: 0, irm: input.irm, vrex: input.vrex, 'group-dro': input.dro }
  return OBJECTIVES.map((objective, i) => {
    const fit = fitInvariant(envs, { objective, weight: weight[objective], steps: input.steps, rate: input.rate })
    progress((i + 1) / OBJECTIVES.length)
    return { ...fit, objective }
  })
}
