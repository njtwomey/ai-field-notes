import { pairwiseSimilarities } from 'omai-engine/distances'
import { graph, pagerank } from 'omai-engine/graph'
import { rougeL, rougeN } from 'omai-engine/metrics'
import { toDense } from 'omai-engine/numerics/sparse'
import { toArray } from 'omai-engine/tensor'
import { tfidfVectorize } from 'omai-engine/text'

/** A short news article, one sentence per entry. Sentence 8 restates sentence 1. */
export const ARTICLE: readonly string[] = [
  'The Harbour Bridge will close for six weeks from 3 March while engineers replace its cracked steel bearings.',
  'Inspectors found cracks in four of the twelve steel bearings during a routine survey in January.',
  'About 40,000 vehicles cross the bridge each day, and the council expects long delays on the ring road.',
  'The council will run free shuttle buses every ten minutes between the two ferry terminals.',
  'Engineers said that replacing the bearings now would prevent a longer closure later.',
  'The bridge opened in 1962 and was last refurbished in 1998.',
  'Local traders said the closure would hurt business during the spring festival.',
  'The council confirmed that the bridge will close for six weeks from 3 March.',
]

/** A two-sentence reference summary of {@link ARTICLE}, written by hand. */
export const REFERENCE =
  'The Harbour Bridge closes for six weeks from 3 March to replace cracked bearings. Free shuttle buses will run, but 40,000 daily drivers face delays.'

export type Scorer = 'lead' | 'centroid' | 'textrank'

export interface SentenceGeometry {
  /** Cosine similarity of the TF-IDF vectors of every pair of sentences, n × n. */
  readonly similarity: number[][]
  /** Relevance of each sentence under each scorer, scaled so the most relevant sentence scores 1. */
  readonly relevance: Record<Scorer, number[]>
}

const scaleToMax = (v: number[]): number[] => {
  const m = Math.max(...v)
  return v.map((x) => x / m)
}

/**
 * TF-IDF vectors of the sentences (English stop words removed), their pairwise cosine similarities and three
 * relevance scores: position (lead), cosine similarity to the mean TF-IDF vector (centroid), and PageRank on the
 * graph whose edge weights are the similarities (TextRank).
 */
export function sentenceGeometry(sentences: readonly string[]): SentenceGeometry {
  const n = sentences.length
  const X = toArray(toDense(tfidfVectorize(sentences, { stopWords: 'english' }).matrix)) as number[][]
  const similarity = toArray(pairwiseSimilarities(X, undefined, 'cosine')) as number[][]
  const centre = X[0].map((_, j) => X.reduce((s, row) => s + row[j], 0) / n)
  const centroid = (toArray(pairwiseSimilarities(X, [centre], 'cosine')) as number[][]).map((r) => r[0])
  const edges: [number, number, number][] = []
  for (let i = 0; i < n; i++)
    for (let j = i + 1; j < n; j++) if (similarity[i][j] > 0) edges.push([i, j, similarity[i][j]])
  const textrank = Array.from(pagerank(graph(edges, { nodes: n })))
  const lead = sentences.map((_, i) => (n - i) / n)
  return {
    similarity,
    relevance: { lead, centroid: scaleToMax(centroid), textrank: scaleToMax(textrank) },
  }
}

export interface MmrSelection {
  /** Selected sentence indices, in the order they were picked. */
  readonly order: number[]
  /** The MMR score of each pick when it was made. */
  readonly gains: number[]
}

/**
 * Maximal marginal relevance (Carbonell and Goldstein, 1998): pick k items greedily, each maximising
 * lambda * relevance - (1 - lambda) * (largest similarity to an item already picked). Ties go to the earlier item.
 * Stands in for a missing engine function (OMAI_ENGINE_GAPS.md, RP-10 and nlp-tasks-1).
 */
export function mmrSelect(
  relevance: readonly number[],
  similarity: readonly (readonly number[])[],
  k: number,
  lambda: number,
): MmrSelection {
  const order: number[] = []
  const gains: number[] = []
  const n = relevance.length
  while (order.length < Math.min(k, n)) {
    let best = -1
    let bestGain = -Infinity
    for (let i = 0; i < n; i++) {
      if (order.includes(i)) continue
      const redundancy = order.length === 0 ? 0 : Math.max(...order.map((j) => similarity[i][j]))
      const gain = lambda * relevance[i] - (1 - lambda) * redundancy
      if (gain > bestGain) {
        best = i
        bestGain = gain
      }
    }
    order.push(best)
    gains.push(bestGain)
  }
  return { order, gains }
}

export interface SummaryScores {
  /** ROUGE-1 and ROUGE-2 recall and F1, ROUGE-L F1, all in [0, 1]. */
  readonly rouge1: { readonly recall: number; readonly f1: number }
  readonly rouge2: { readonly recall: number; readonly f1: number }
  readonly rougeL: number
  readonly words: number
}

const recallAndF1 = (r: { estimate: { value: number }; breakdown?: Readonly<Record<string, number>> }) => ({
  recall: r.breakdown?.['recall'] ?? Number.NaN,
  f1: r.estimate.value,
})

/** ROUGE scores (Porter-stemmed) of a summary against one reference, and its length in words. */
export function scoreSummary(summary: string, reference: string): SummaryScores {
  return {
    rouge1: recallAndF1(rougeN([reference], [summary], { n: 1, stem: true })),
    rouge2: recallAndF1(rougeN([reference], [summary], { n: 2, stem: true })),
    rougeL: rougeL([reference], [summary], { stem: true }).estimate.value,
    words: summary.split(/\s+/).filter(Boolean).length,
  }
}

/** Largest similarity of each sentence to the other selected sentences (0 when none is selected). */
export function redundancy(similarity: readonly (readonly number[])[], selected: readonly number[]): number[] {
  return similarity.map((row, i) => {
    const others = selected.filter((j) => j !== i)
    return others.length === 0 ? 0 : Math.max(...others.map((j) => row[j]))
  })
}
