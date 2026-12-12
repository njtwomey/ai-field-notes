/**
 * Training a bi-encoder for retrieval (text-embedding-models figure): the bag-of-words encoder of `retrieval.ts`,
 * trained by minibatch Adam on omai-engine `infoNce` with in-batch negatives over query-passage pairs. Every few steps
 * it is scored on 300 held-out pairs, alone and fused with BM25 by reciprocal rank fusion (omai-engine
 * `reciprocalRankFusion`); BM25 alone is the lexical baseline.
 */

import { valueAndGrad } from 'omai-engine/autodiff'
import { infoNce } from 'omai-engine/losses'
import { adam, applyUpdates } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { toArray, type Value } from 'omai-engine/tensor'
import { reciprocalRankFusion } from 'omai-engine/text'
import { retrievalPairs, sharedSpellings, uniformStream } from './corpora'
import {
  biEncoder,
  bm25Matrix,
  cosineScores,
  embedPairs,
  rankingScores,
  retrievalVocabulary,
  type BiEncoderParams,
} from './retrieval'

export interface BiEncoderInput {
  /** The fraction of concepts spelt the same in queries and passages. */
  readonly shared: number
  readonly batch: number
  readonly temperature: number
  readonly steps: number
  readonly seed: number
}

export interface Scores {
  readonly recall1: number
  readonly recall10: number
  readonly mrr: number
}

export interface Checkpoint {
  readonly step: number
  readonly dense: Scores
  readonly hybrid: Scores
}

export interface BiEncoderResult {
  readonly checkpoints: Checkpoint[]
  readonly bm25: Scores
}

const TRAIN = 1500
const TEST = 300
const DIMENSION = 32
const RATE = 0.01

export function trainBiEncoder(input: BiEncoderInput, progress: (fraction: number) => void): BiEncoderResult {
  const spelling = sharedSpellings(input.shared, input.seed)
  const train = retrievalPairs(TRAIN, spelling, input.seed, 0)
  const test = retrievalPairs(TEST, spelling, input.seed, 1)
  const id = retrievalVocabulary([...train, ...test])
  const ids = (words: readonly string[]) => words.map((w) => id.get(w) ?? 0)
  const encoder = biEncoder(id.size, DIMENSION)
  const lexical = bm25Matrix(test)

  const score = (p: BiEncoderParams, step: number): Checkpoint => {
    const e = embedPairs(encoder, p, test, id)
    const dense = cosineScores(e.queries, e.passages)
    return {
      step,
      dense: rankingScores(dense),
      hybrid: rankingScores(toArray(reciprocalRankFusion([dense, lexical])) as number[][]),
    }
  }

  const n = Math.min(input.batch, TRAIN)
  const every = Math.max(5, Math.round(input.steps / 20))
  const u = uniformStream(input.seed, 52)
  let params = encoder.init(keyFromPath(input.seed, 51))
  const optimiser = adam({ learningRate: RATE })
  let state = optimiser.init(params)
  const checkpoints = [score(params, 0)]
  for (let step = 1; step <= input.steps; step++) {
    const rows = Array.from({ length: n }, () => Math.min(TRAIN - 1, Math.floor(u() * TRAIN)))
    const q = rows.map((r) => ids(train[r]?.query ?? []))
    const pos = rows.map((r) => ids(train[r]?.passage ?? []))
    const loss = (p: BiEncoderParams): Value =>
      infoNce(encoder.encode(p, q), encoder.encode(p, pos), { temperature: input.temperature })
    const { grad } = valueAndGrad(loss)(params)
    const update = optimiser.update(grad, state, params)
    state = update.state
    params = applyUpdates(params, update.updates) as BiEncoderParams
    if (step % every === 0 || step === input.steps) checkpoints.push(score(params, step))
    if (step % 20 === 0) progress(step / input.steps)
  }
  return { checkpoints, bm25: rankingScores(lexical) }
}
