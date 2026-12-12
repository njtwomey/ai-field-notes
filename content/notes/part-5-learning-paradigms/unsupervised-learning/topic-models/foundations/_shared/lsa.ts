/**
 * Latent semantic analysis of a five-document corpus, composed from engine calls: the term matrix from
 * `countVectorize` and `inverseDocumentFrequency`, the truncated SVD from `truncatedSvd`, and cosines from
 * `similarity`.
 */
import { truncatedSvd } from 'omai-engine/decomposition'
import { similarity } from 'omai-engine/distances'
import { toDense } from 'omai-engine/numerics/sparse'
import { item, toArray } from 'omai-engine/tensor'
import { countVectorize, inverseDocumentFrequency } from 'omai-engine/text'

/** The worked example's five documents. */
export const DOCUMENTS = ['car engine', 'automobile engine', 'flower petal', 'flower garden', 'engine garden']
export const DOC_NAMES = DOCUMENTS.map((_, d) => `d${d + 1}`)

export type Weighting = 'counts' | 'tf-idf'

/** The weighted matrix, documents by terms (`x[d][w]`, the transpose of the note's term–document matrix). */
export type TermMatrix = { terms: readonly string[]; x: number[][]; idf: number[] }

const counted = countVectorize(DOCUMENTS)
const COUNTS = toArray(toDense(counted.matrix)) as number[][]
/** idf_w = log(D / df_w): the engine's unsmoothed idf, log(D / df_w) + 1, less one. */
const IDF = inverseDocumentFrequency(counted.matrix, { smoothIdf: false }).map((v) => v - 1)
export const TERMS = counted.vectorizer.featureNames

/** The documents' term matrix with raw counts or tf–idf weights tf_wd log(D / df_w). */
export function termMatrix(weighting: Weighting): TermMatrix {
  const idf = weighting === 'tf-idf' ? IDF : TERMS.map(() => 1)
  return { terms: TERMS, x: COUNTS.map((row) => row.map((n, w) => n * idf[w])), idf }
}

/** A query's weighted term vector: 1 for each chosen term, times the term's idf. */
export const queryVector = (m: TermMatrix, words: readonly string[]): number[] =>
  m.terms.map((t, w) => (words.includes(t) ? m.idf[w] : 0))

/** Cosine similarity (engine `similarity`), 0 when either vector is zero. */
export function cosine(a: readonly number[], b: readonly number[]): number {
  const zero = (v: readonly number[]) => v.every((x) => Math.abs(x) < 1e-12)
  return zero(a) || zero(b) ? 0 : item(similarity([...a], [...b], 'cosine'))
}

/** The rank-k analysis: singular values, latent directions, document coordinates and the rank-k reconstruction. */
export type Lsa = {
  /** All singular values of the matrix, largest first. */
  singularValues: number[]
  /** directions[j][w]: the j-th latent direction u_j in term space, signed so its entries sum to a positive number. */
  directions: number[][]
  /** docs[d][j]: document d's coordinates on the k directions, the columns of Σ_k V_kᵀ. */
  docs: number[][]
  /** reconstruction[d][w]: the rank-k approximation A_k, transposed like `x`. */
  reconstruction: number[][]
  /** Fold a weighted term vector into the latent space: U_kᵀ q. */
  fold: (q: readonly number[]) => number[]
}

/** Truncated SVD of the term matrix at rank k (engine `truncatedSvd`, exact solver). */
export function lsa(m: TermMatrix, k: number): Lsa {
  const all = truncatedSvd.with({ nComponents: Math.min(m.x.length, m.terms.length), solver: 'full' }).fit({ x: m.x })
  const fit = truncatedSvd.with({ nComponents: k, solver: 'full' }).fit({ x: m.x })
  const sign = fit.params.components.map((row) => (row.reduce((a, b) => a + b, 0) < 0 ? -1 : 1))
  const directions = fit.params.components.map((row, j) => row.map((v) => v * sign[j]))
  const docs = (toArray(fit.transform(m.x)) as number[][]).map((row) => row.map((v, j) => v * sign[j]))
  const reconstruction = toArray(fit.inverseTransform(fit.transform(m.x))) as number[][]
  const fold = (q: readonly number[]) => directions.map((u) => u.reduce((s, v, w) => s + v * q[w], 0))
  return { singularValues: all.params.singularValues, directions, docs, reconstruction, fold }
}
