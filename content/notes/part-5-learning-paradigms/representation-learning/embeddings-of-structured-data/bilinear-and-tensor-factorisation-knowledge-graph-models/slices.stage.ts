/**
 * DistMult and ComplEx trained on the same small family graph (omai-engine `trainKg`, `rankKg`), for the
 * tensor-slices figure: the predicted probability σ(f(h, r, t)) of every (head, tail) pair for each relation, and the
 * filtered mean reciprocal rank on the training triples. Runs in the stage worker.
 */

import { rankKg, trainKg } from 'omai-engine/embedding'
import { keyFromPath } from 'omai-engine/random'
import { HOUSEHOLD, PEOPLE, RELATIONS } from '../_shared/family'

/** The settings shared by both models. */
export interface SlicesInput {
  /** Real coordinates for DistMult; complex coordinates for ComplEx. */
  readonly dimension: number
  readonly steps: number
  readonly negatives: number
  /** The L2 penalty on the vectors used by each batch. */
  readonly l2: number
  readonly seed: number
}

/** One model's predictions. */
export interface ModelSlices {
  /** `probabilities[r][h][t]` = σ(f(h, r, t)), for every relation of {@link RELATIONS}. */
  readonly probabilities: number[][][]
  /** Filtered MRR over the training triples, heads and tails. */
  readonly mrr: number
  readonly seconds: number
}

/** Both models on the family graph. */
export interface SlicesResult {
  readonly distmult: ModelSlices
  readonly complex: ModelSlices
}

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x))

/** Fit DistMult and ComplEx to the parent, marriage and sibling triples, and score every possible triple. */
export function tensorSlices(input: SlicesInput, progress: (fraction: number) => void): SlicesResult {
  const train = {
    heads: HOUSEHOLD.map((x) => x[0]),
    relations: HOUSEHOLD.map((x) => x[1]),
    tails: HOUSEHOLD.map((x) => x[2]),
  }
  const run = (model: 'distmult' | 'complex', done: number): ModelSlices => {
    const start = Date.now()
    const fit = trainKg(
      train,
      PEOPLE.length,
      RELATIONS.length,
      {
        model,
        dimension: input.dimension,
        loss: 'negative-sampling',
        margin: 0,
        negatives: input.negatives,
        l2: input.l2,
        solver: { kind: 'gradient', learningRate: 0.05, batch: HOUSEHOLD.length, optimiser: { kind: 'adam' } },
        maxSteps: input.steps,
      },
      keyFromPath(input.seed, model === 'distmult' ? 1 : 2),
    )
    progress(done)
    const probabilities = RELATIONS.map((_, r) =>
      PEOPLE.map((_h, h) => PEOPLE.map((_t, t) => sigmoid(fit.score(h, r, t)))),
    )
    return {
      probabilities,
      mrr: rankKg(fit, HOUSEHOLD, HOUSEHOLD, { heads: true }).mrr,
      seconds: (Date.now() - start) / 1000,
    }
  }
  const distmult = run('distmult', 0.4)
  const complex = run('complex', 1)
  return { distmult, complex }
}
