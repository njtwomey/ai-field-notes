/**
 * Worker stages of the post-training figures: the toy policy's preference-optimisation run (likelihood displacement),
 * the same pair trained under several preference losses side by side (preference-optimisation variants) and GRPO on the
 * coverage problem (sharpening and coverage). Inputs and results are plain arrays.
 */
import { matmul, tensor, toArray } from 'omai-engine/tensor'
import {
  coverageRun,
  preferenceTrace,
  type CoverageRun,
  type PreferenceLoss,
  type PreferenceOptions,
  type PreferenceSnapshot,
  type Variant,
} from './toy-policy.ts'

/** Input of {@link preference}. */
export interface PreferenceInput {
  readonly features: number[][]
  readonly theta0: number[]
  readonly options: PreferenceOptions
}

/** Result of {@link preference}. */
export interface PreferenceRun {
  readonly snapshots: PreferenceSnapshot[]
  /** The policy's mean feature Σ_k π(k) φ_k at each step: where the probability mass sits in feature space. */
  readonly mean: number[][]
}

/** The toy policy trained on one preference pair, every step recorded. */
export function preference(input: PreferenceInput, progress: (fraction: number) => void): PreferenceRun {
  const snapshots = preferenceTrace(input.features, input.theta0, input.options)
  const mean = toArray(matmul(tensor(snapshots.map((s) => s.probs)), tensor(input.features))) as number[][]
  progress(1)
  return { snapshots, mean }
}

/** Input of {@link variants}: one pair, the losses to compare, and the run they share. */
export interface VariantsInput {
  readonly features: number[][]
  readonly theta0: number[]
  /** Each loss with its own β (IPO's τ, ORPO's λ) and NLL weight. */
  readonly runs: { readonly loss: PreferenceLoss; readonly beta: number; readonly nllWeight: number }[]
  readonly labelSmoothing: number
  readonly learningRate: number
  readonly steps: number
}

/** Per run: the log-probabilities of the chosen and rejected responses, and the largest probability of any other response. */
export interface VariantRun {
  readonly logpChosen: number[]
  readonly logpRejected: number[]
  readonly otherMax: number[]
  /** The policy's probabilities at the last step. */
  readonly final: number[]
}

/** The toy policy trained on one pair (chosen 0 over rejected 1) under each loss, with Adam, every step recorded. */
export function variants(input: VariantsInput, progress: (fraction: number) => void): VariantRun[] {
  return input.runs.map((run, i) => {
    const snaps = preferenceTrace(input.features, input.theta0, {
      chosen: 0,
      rejected: 1,
      beta: run.beta,
      loss: run.loss,
      labelSmoothing: input.labelSmoothing,
      nllWeight: run.nllWeight,
      optimiser: 'adam',
      learningRate: input.learningRate,
      steps: input.steps,
    })
    progress((i + 1) / input.runs.length)
    return {
      logpChosen: snaps.map((s) => s.logpChosen),
      logpRejected: snaps.map((s) => s.logpRejected),
      otherMax: snaps.map((s) => Math.max(...s.probs.slice(2))),
      final: snaps[snaps.length - 1].probs,
    }
  })
}

/** Input of {@link coverage}. */
export interface CoverageInput {
  readonly prompts: number
  readonly strategies: number
  readonly density: number
  readonly variant: Variant
  readonly groupSize: number
  readonly learningRate: number
  readonly beta: number
  readonly steps: number
  readonly seed: number
}

/** GRPO on a coverage problem drawn from the seed. */
export function coverage(input: CoverageInput, progress: (fraction: number) => void): CoverageRun {
  const run = coverageRun(input)
  progress(1)
  return run
}
