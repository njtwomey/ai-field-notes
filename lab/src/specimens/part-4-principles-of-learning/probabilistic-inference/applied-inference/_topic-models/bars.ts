/**
 * The bars corpus and a collapsed variational run of LDA on it, composed from omai-engine: Griffiths and Steyvers'
 * bars topics (three rows and three columns of a 3 × 3 grid of words), documents drawn from them with Dirichlet
 * mixtures (`random.dirichlet`, `random.categorical`), and collapsed variational Bayes (CVB0,
 * `collapsedMixtureAlgorithm` of omai-engine/probprog) stepped one sweep at a time, with the topic estimates and the
 * plug-in log-likelihood of each sweep.
 */
import { collapsedMixtureAlgorithm, type DirichletMixture } from 'omai-engine/probprog'
import { categorical, dirichlet, Generator as RandomGenerator, keyFromPath } from 'omai-engine/random'
import {
  add,
  div,
  full,
  log,
  matmul,
  mul,
  oneHot,
  reshape,
  sum,
  toArray,
  toFlat,
  transpose,
} from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

export const K = 6
export const V = 9
export const WORDS_PER_DOC = 40
export const ALPHA = 0.3
export const BETA = 0.1

/** Griffiths & Steyvers' bars: on a 3 × 3 grid of words, three row topics and three column topics. */
export const BARS: number[][] = [
  ...[0, 1, 2].map((r) => Array.from({ length: V }, (_, w) => (Math.floor(w / 3) === r ? 1 / 3 : 0))),
  ...[0, 1, 2].map((c) => Array.from({ length: V }, (_, w) => (w % 3 === c ? 1 / 3 : 0))),
]

/**
 * `docs` documents of 40 words: each mixes the bar topics with weights from Dir(0.3), each word's topic is drawn
 * from the mixture and the word from that topic.
 */
export function barsCorpus(docs: number, seed: number): number[][] {
  const g = new RandomGenerator(keyFromPath(0, 'lab/bars', seed))
  return Array.from({ length: docs }, () => {
    const theta = toFlat(dirichlet(g.nextKey(), full([K], ALPHA), 1))
    const z = toFlat(categorical(g.nextKey(), theta, [WORDS_PER_DOC]))
    const byTopic = BARS.map((p) => toFlat(categorical(g.nextKey(), p, [WORDS_PER_DOC])))
    return z.map((k, n) => byTopic[k]?.[n] ?? 0)
  })
}

/** LDA as the collapsed engine's model: a label per word, a Dir(α) mixture per document, Dir(β) topics over V words. */
export const LDA: DirichletMixture = {
  components: K,
  alpha: ALPHA,
  emission: { kind: 'categorical', vocabulary: V, beta: BETA },
}

export type LdaRun = {
  /** The estimated topics after each sweep (sweep 0 is the random start), `[K][V]` each. */
  topics: number[][][]
  /** log p(w | θ̂, φ̂) after each sweep, with the mixtures and topics at their expected counts. */
  logLikelihood: number[]
  tokens: number
}

/**
 * CVB0 on the corpus for `sweeps` sweeps: a generator that yields its progress and returns, for every sweep, the
 * topic estimates φ̂_kw = (n_kw + β) / (n_k + Vβ) from the expected counts and the plug-in log-likelihood.
 */
export function* ldaRun(
  corpus: readonly (readonly number[])[],
  sweeps: number,
  seed: number,
  damping = 0,
): Generator<number, LdaRun> {
  const x = corpus.flat()
  const group = corpus.flatMap((doc, d) => doc.map(() => d))
  const X = oneHot(x, V)
  const D = corpus.length
  const algorithm = collapsedMixtureAlgorithm(LDA, { x, group }, { bound: false, tol: 0, damping })
  const topics: number[][][] = []
  const logLikelihood: number[] = []
  for (const { state, t } of iterate(algorithm, { seed, maxSteps: sweeps })) {
    const gamma = state.gamma
    const nkw = add(matmul(transpose(gamma), X), BETA)
    const phi = div(nkw, sum(nkw, 1, true))
    // Every document has the same length, so a document's counts are a sum over its block of words.
    const ndk = add(sum(reshape(gamma, [D, WORDS_PER_DOC, K]), 1, true), ALPHA)
    const theta = div(ndk, sum(ndk, 2, true))
    // p(w_i) = Σ_k θ̂_{d(i) k} φ̂_{k w_i}
    const p = sum(mul(theta, reshape(matmul(X, transpose(phi)), [D, WORDS_PER_DOC, K])), 2)
    topics.push(toArray(phi) as number[][])
    logLikelihood.push(toFlat(sum(log(p)))[0] ?? Number.NaN)
    if (t % 10 === 0) yield t / sweeps
  }
  return { topics, logLikelihood, tokens: x.length }
}
