/**
 * The heavy runs of the continual-learning figures, for the site's stage worker: each function trains the networks of
 * one figure with `continual.ts` and returns plain arrays.
 */
import {
  backboneOf,
  type Backbone,
  continualRun,
  frozenRun,
  type RunResult,
  type Scenario,
  streamOf,
} from './continual'

/** Training settings shared by the runs. */
export interface Training {
  readonly hidden: number
  readonly epochs: number
  readonly rate: number
  readonly seed: number
}

/** Fine-tuning and online EWC on the stream of one scenario. */
export function regularisationRuns(
  input: Training & { readonly scenario: Scenario; readonly lambda: number },
  progress: (fraction: number) => void,
): { finetune: RunResult; ewc: RunResult } {
  const tasks = streamOf(input.scenario, input.seed)
  const finetune = continualRun({ ...input, method: 'finetune' }, tasks)
  progress(0.4)
  const ewc = continualRun({ ...input, method: 'ewc' }, tasks)
  progress(1)
  return { finetune, ewc }
}

/** Class-incremental experience replay at each memory size, and joint training as the reference. */
export function replaySweep(
  input: Training & { readonly memories: number[] },
  progress: (fraction: number) => void,
): { memories: number[]; runs: RunResult[]; joint: RunResult } {
  const tasks = streamOf('class', input.seed)
  const total = input.memories.length + 1
  const runs = input.memories.map((memory, i) => {
    const r = continualRun({ ...input, scenario: 'class', method: memory > 0 ? 'replay' : 'finetune', memory }, tasks)
    progress((i + 1) / total)
    return r
  })
  const joint = continualRun({ ...input, scenario: 'class', method: 'joint' }, tasks)
  progress(1)
  return { memories: input.memories, runs, joint }
}

/** A linear head trained in turn, with replay and jointly, and the nearest class mean, on one frozen backbone. */
export function frozenRuns(
  input: Omit<Training, 'hidden'> & { readonly backbone: Backbone; readonly memory: number },
  progress: (fraction: number) => void,
): { head: RunResult; replay: RunResult; ncm: RunResult; joint: RunResult } {
  const features = backboneOf(input.backbone, input.seed)
  progress(0.2)
  const head = frozenRun({ ...input, method: 'head' }, features)
  progress(0.4)
  const replay = frozenRun({ ...input, method: 'replay' }, features)
  progress(0.6)
  const ncm = frozenRun({ ...input, method: 'ncm' }, features)
  progress(0.7)
  const joint = frozenRun({ ...input, method: 'joint' }, features)
  progress(1)
  return { head, replay, ncm, joint }
}
