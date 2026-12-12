/**
 * The pendulum imitation studies, in the site worker (see `./pendulum-imitation`): behavioural cloning from expert
 * episodes with the cloned policy's episodes from a grid of starts, and behavioural cloning beside DAgger round by round.
 */
import type { PendulumState } from 'omai-engine/environments'
import {
  cumulativeCost,
  expertPolicy,
  GRID_OMEGA,
  GRID_THETA,
  type ImitationInput,
  type Path,
  rollout,
  type Round,
  runImitation,
  testStarts,
  upright,
} from './pendulum-imitation'

export type CloneInput = Omit<ImitationInput, 'method' | 'iterations'>

export type CloneStudy = {
  readonly round: Round
  /** The clone's episode from each grid start, row by row (omega outer, theta inner), and whether it ends upright. */
  readonly grid: Path[]
  readonly gridUp: number[]
  /** Mean cumulative cost over the test starts after each step, for the expert and the clone. */
  readonly expertCost: number[]
  readonly cloneCost: number[]
  readonly expertUpright: number
}

/** Behavioural cloning: one round of `episodes` expert episodes, then the clone evaluated. */
export function cloneStudy(input: CloneInput, progress: (fraction: number) => void): CloneStudy {
  let grid: Path[] = []
  let cloneCost: number[] = []
  const starts = testStarts(input.tests)
  const [round] = runImitation({ ...input, method: 'bc', iterations: 1 }, (policy) => {
    grid = GRID_OMEGA.flatMap((w) => GRID_THETA.map((th) => rollout(policy, [th, w] as PendulumState)))
    cloneCost = cumulativeCost(policy, starts)
  })
  progress(1)
  return {
    round,
    grid,
    gridUp: grid.map((p) => (upright(p) ? 1 : 0)),
    expertCost: cumulativeCost(expertPolicy, starts),
    cloneCost,
    expertUpright: starts.filter((s) => upright(rollout(expertPolicy, s))).length / starts.length,
  }
}

export type DaggerInput = Omit<ImitationInput, 'method'>

export type DaggerStudy = {
  readonly bc: Round[]
  readonly dagger: Round[]
  /** The expert's mean episode cost on the test starts. */
  readonly expertCost: number
}

/** Behavioural cloning and DAgger with the same rounds, labels and network. */
export function daggerStudy(input: DaggerInput, progress: (fraction: number) => void): DaggerStudy {
  const bc = runImitation({ ...input, method: 'bc' }, undefined, (f) => progress(f / 2))
  const dagger = runImitation({ ...input, method: 'dagger' }, undefined, (f) => progress(0.5 + f / 2))
  const costs = cumulativeCost(expertPolicy, testStarts(input.tests))
  return { bc, dagger, expertCost: costs[costs.length - 1] ?? 0 }
}
