/**
 * A bag-of-words bi-encoder for the retrieval corpus of `corpora.ts` (text-embedding-models and
 * matryoshka-and-compressed-embeddings figures): one omai-engine `Embedding` table shared by queries and passages,
 * mean-pooled over the words and passed through one `Linear` layer. Evaluation ranks every test passage for every test
 * query by cosine similarity and scores the ranking with omai-engine `recallAtK` and `meanReciprocalRank`; the
 * lexical baseline ranks by `bm25Scores`.
 */

import { meanReciprocalRank, recallAtK } from 'omai-engine/metrics'
import { Embedding, functional, Linear, type Params } from 'omai-engine/nn'
import { foldIn, type Key } from 'omai-engine/random'
import { bm25, bm25Scores } from 'omai-engine/text'
import { mean, tensor, toArray, type Value } from 'omai-engine/tensor'
import type { RetrievalPair } from './corpora'

/** Token ids of every word in the pairs. */
export function retrievalVocabulary(pairs: readonly RetrievalPair[]): Map<string, number> {
  const id = new Map<string, number>()
  for (const p of pairs) for (const w of [...p.passage, ...p.query]) if (!id.has(w)) id.set(w, id.size)
  return id
}

export type BiEncoderParams = { embed: Params; project: Params }

/** The encoder: `init` its parameters, `encode` a batch of equal-length token-id lists to `[N, D]`. */
export function biEncoder(vocabulary: number, dimension: number) {
  const embed = functional(new Embedding(vocabulary, dimension))
  const project = functional(new Linear(dimension, dimension))
  return {
    init: (key: Key): BiEncoderParams => ({ embed: embed.init(foldIn(key, 0)), project: project.init(foldIn(key, 1)) }),
    encode: (p: BiEncoderParams, ids: readonly (readonly number[])[]): Value =>
      project.apply(p.project, mean(embed.apply(p.embed, tensor(ids as number[][], { dtype: 'int32' })), 1)),
  }
}

/** Rows scaled to unit length. */
export function unitRows(z: readonly (readonly number[])[]): number[][] {
  return z.map((r) => {
    const n = Math.hypot(...r)
    return r.map((x) => (n > 0 ? x / n : 0))
  })
}

/** Recall at 1 and 10 and mean reciprocal rank of a score matrix `[Q, P]` whose query i is answered by passage i. */
export function rankingScores(scores: readonly (readonly number[])[]): {
  recall1: number
  recall10: number
  mrr: number
} {
  const relevant = scores.map((row, i) => row.map((_, j) => (i === j ? 1 : 0)))
  return {
    recall1: recallAtK(relevant, scores as number[][], { k: 1 }).estimate.value,
    recall10: recallAtK(relevant, scores as number[][], { k: 10 }).estimate.value,
    mrr: meanReciprocalRank(relevant, scores as number[][]).estimate.value,
  }
}

/** Cosine scores of unit query rows against unit passage rows. */
export function cosineScores(
  queries: readonly (readonly number[])[],
  passages: readonly (readonly number[])[],
): number[][] {
  return queries.map((q) => passages.map((p) => q.reduce((s, x, k) => s + x * (p[k] ?? 0), 0)))
}

/** BM25 scores of every query against every passage. */
export function bm25Matrix(pairs: readonly RetrievalPair[]): number[][] {
  const index = bm25(pairs.map((p) => p.passage))
  return pairs.map((p) => bm25Scores(index, p.query))
}

/** Unit embeddings of the passages and queries of some pairs. */
export function embedPairs(
  encoder: ReturnType<typeof biEncoder>,
  params: BiEncoderParams,
  pairs: readonly RetrievalPair[],
  id: ReadonlyMap<string, number>,
): { passages: number[][]; queries: number[][] } {
  const ids = (words: readonly string[]) => words.map((w) => id.get(w) ?? 0)
  return {
    passages: unitRows(
      toArray(
        encoder.encode(
          params,
          pairs.map((p) => ids(p.passage)),
        ),
      ) as number[][],
    ),
    queries: unitRows(
      toArray(
        encoder.encode(
          params,
          pairs.map((p) => ids(p.query)),
        ),
      ) as number[][],
    ),
  }
}
