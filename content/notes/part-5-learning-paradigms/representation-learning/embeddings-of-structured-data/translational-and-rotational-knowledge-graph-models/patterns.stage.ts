/**
 * TransE and RotatE trained on the same synthetic kinship graph (omai-engine `kinshipTriples`, `trainKg`, `rankKg`),
 * for the relation-patterns figure: filtered mean reciprocal rank on held-out triples for each relation, the length of
 * each TransE translation and the phases of each RotatE rotation. Runs in the stage worker.
 */

import { generate } from 'omai-engine/data'
import { kinshipTriples } from 'omai-engine/datasets'
import { type KgEmbedding, rankKg, trainKg } from 'omai-engine/embedding'
import { keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

/** The settings shared by both models. */
export interface PatternsInput {
  /** Coordinates per entity (complex coordinates for RotatE). */
  readonly dimension: number
  readonly steps: number
  /** The shift γ of the negative-sampling loss. */
  readonly margin: number
  readonly negatives: number
  /** The share of true triples given for training; the rest are held out. */
  readonly observed: number
  readonly seed: number
}

/** One model's results. */
export interface ModelPatterns {
  /** Filtered MRR on all held-out triples, heads and tails. */
  readonly mrr: number
  /** Filtered MRR on the held-out triples of each relation (NaN when a relation has none). */
  readonly perRelation: number[]
  /** For each relation, the length of its TransE translation or its RotatE phases in radians. */
  readonly relations: number[][]
  readonly seconds: number
}

/** Both models on one graph. */
export interface PatternsResult {
  readonly relationNames: string[]
  readonly entities: number
  readonly train: number
  readonly test: number
  readonly transe: ModelPatterns
  readonly rotate: ModelPatterns
}

type Triple = readonly [number, number, number]

/** Train TransE and RotatE on a kinship graph and evaluate them per relation. */
export function relationPatterns(input: PatternsInput, progress: (fraction: number) => void): PatternsResult {
  const data = generate(kinshipTriples, {
    key: keyFromPath(input.seed, 0),
    knobs: { families: 5, generations: 3, children: 2, observed: input.observed },
  })
  const heads = Array.from(toFlat(data.data.heads), Number)
  const relations = Array.from(toFlat(data.data.relations), Number)
  const tails = Array.from(toFlat(data.data.tails), Number)
  const relationNames = [...data.data.relationNames]
  const entities = data.data.entityNames.length
  const extra = data.truth.extra as { allTriples: Triple[]; heldOut: Triple[] }
  const known = extra.allTriples
  const test = extra.heldOut

  const run = (model: 'transe' | 'rotate', share: number, offset: number): ModelPatterns => {
    const start = Date.now()
    const fit = trainKg(
      { heads, relations, tails },
      entities,
      relationNames.length,
      {
        model,
        dimension: input.dimension,
        loss: 'negative-sampling',
        margin: input.margin,
        negatives: input.negatives,
        norm: 2,
        solver: { kind: 'gradient', learningRate: 0.05, batch: 64, optimiser: { kind: 'adam' } },
        maxSteps: input.steps,
      },
      keyFromPath(input.seed, model === 'transe' ? 1 : 2),
    )
    progress(offset + share)
    const evaluate = (triples: readonly Triple[]) =>
      triples.length === 0 ? Number.NaN : rankKg(fit, triples, known, { heads: true }).mrr
    return {
      mrr: evaluate(test),
      perRelation: relationNames.map((_, k) => evaluate(test.filter((x) => x[1] === k))),
      relations: fit.relations.map((row) => describe(model, row)),
      seconds: (Date.now() - start) / 1000,
    }
  }
  const transe = run('transe', 0.25, 0)
  const rotate = run('rotate', 0.75, 0.25)
  return { relationNames, entities, train: heads.length, test: test.length, transe, rotate }
}

/** A relation row as the figure reads it: a TransE translation's length, or RotatE's phases wrapped to (−π, π]. */
function describe(model: KgEmbedding['model'], row: ArrayLike<number>): number[] {
  const values = Array.from(row)
  if (model === 'transe') return [Math.sqrt(values.reduce((s, v) => s + v * v, 0))]
  return values.map((a) => Math.atan2(Math.sin(a), Math.cos(a)))
}
