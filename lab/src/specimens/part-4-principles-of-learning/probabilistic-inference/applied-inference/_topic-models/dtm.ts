/**
 * A dynamic topic model fitted by MAP variational EM, composed from omai-engine for the drifting-topics specimen: the
 * corpus is the `driftingTopics` dataset (topics whose natural parameters follow Gaussian random walks over time
 * slices); the start is one static LDA (`ldaAlgorithm`, batch variational Bayes) shared by every slice; each EM step
 * runs the variational E-step of every slice's documents against that slice's topics (one `ldaAlgorithm` step from
 * point-mass topics, whose sufficient statistics are the expected word counts per topic) and then the most probable
 * chain of each topic's natural parameters given those counts and the random walk of variance σ² (L-BFGS on omai
 * autodiff).
 */
import { generate } from 'omai-engine/data'
import { driftingTopics } from 'omai-engine/datasets'
import { ldaAlgorithm, ldaBound } from 'omai-engine/decomposition'
import { digamma } from 'omai-engine/numerics/special'
import { lbfgs } from 'omai-engine/optim'
import { Generator, keyFromPath } from 'omai-engine/random'
import { add, logsumexp, matmul, mul, reshape, square, sub, sum, tensor, toFlat, type Value } from 'omai-engine/tensor'
import { runAlgorithm } from 'omai-engine/trace'

export interface DtmCorpusSettings {
  readonly slices: number
  readonly perSlice: number
  /** The random-walk step of the planted topics' natural parameters between slices. */
  readonly drift: number
}

export interface DtmCorpus {
  /** Each document's word ids. */
  readonly documents: number[][]
  /** Each document's time slice. */
  readonly times: number[]
  readonly vocabulary: readonly string[]
  /** The planted topics of every slice, [T][K][V]. */
  readonly truth: number[][][]
}

/** Four planted topics over 48 words, drifting over the slices. */
export const PLANTED = 4
const VOCABULARY = 48

export function dtmCorpus(s: DtmCorpusSettings): DtmCorpus {
  const { data, truth } = generate(driftingTopics, {
    knobs: { slices: s.slices, docsPerSlice: s.perSlice, nTopics: PLANTED, vocabulary: VOCABULARY, drift: s.drift },
    key: keyFromPath(0, 'lab/dtm'),
  })
  return {
    documents: (data.tokens ?? []).map((d) => [...d]),
    times: data.labels === undefined ? [] : Array.from(toFlat(data.labels), (v) => Number(v)),
    vocabulary: data.vocabulary ?? [],
    truth: (truth.latents?.['topics'] ?? []) as number[][][],
  }
}

export interface DtmInput extends DtmCorpusSettings {
  readonly seed: number
  readonly topics: number
  readonly variance: number
  readonly alpha: number
  readonly steps: number
}

export interface DtmCheckpoint {
  readonly step: number
  /** Topic-word probabilities, row-major [T, K, V]. */
  readonly topicWord: Float64Array
}

export interface DtmRun {
  readonly shape: { readonly T: number; readonly K: number; readonly V: number }
  readonly steps: number
  /** The topics at every step, from step 0 (the static LDA's). */
  readonly checkpoints: DtmCheckpoint[]
  readonly history: {
    readonly step: number[]
    /** The evidence lower bound of the words plus the log prior of the topic chains. */
    readonly objective: number[]
    /** The evidence lower bound per token. */
    readonly bound: number[]
  }
}

const POINT_MASS = 1e9
const ETA = 1e-9
const START_VARIANCE = 10

/** Word counts per document, [D][V]. */
const countsOf = (docs: readonly (readonly number[])[], V: number) =>
  docs.map((d) => {
    const row = new Array<number>(V).fill(0)
    for (const w of d) row[w] = (row[w] ?? 0) + 1
    return row
  })

/** Softmax of each row of natural parameters, [T, K, V] row-major. */
function probabilities(beta: Float64Array, rows: number, V: number): Float64Array {
  const out = new Float64Array(beta.length)
  for (let r = 0; r < rows; r++) {
    let m = -Infinity
    for (let w = 0; w < V; w++) m = Math.max(m, beta[r * V + w] ?? 0)
    let z = 0
    for (let w = 0; w < V; w++) z += Math.exp((beta[r * V + w] ?? 0) - m)
    for (let w = 0; w < V; w++) out[r * V + w] = Math.exp((beta[r * V + w] ?? 0) - m) / z
  }
  return out
}

/**
 * The variational E-step of one slice's documents against fixed topics phi [K, V]: `ldaAlgorithm` from point-mass
 * topics with a vanishing online weight (so the topics stay put) evaluates the documents' Dirichlet parameters gamma
 * and the bound at them; the topic prior's term is taken off with `ldaBound` of an empty corpus. The expected word
 * counts per topic follow from gamma: n_kw = Σ_d c_dw exp(E log θ_dk) φ_kw / Σ_j exp(E log θ_dj) φ_jw.
 */
function sliceEStep(docs: number[][], phi: Float64Array, K: number, V: number, alpha: number) {
  const topics = Array.from({ length: K }, (_, k) =>
    Array.from({ length: V }, (_, w) => POINT_MASS * (phi[k * V + w] ?? 0) + ETA),
  )
  const state = runAlgorithm(
    ldaAlgorithm(docs, topics, {
      docTopicPrior: alpha,
      topicWordPrior: ETA,
      learningMethod: 'online',
      learningOffset: 1e30,
      batchSize: docs.length,
      docInit: 'constant',
    }),
    { maxSteps: 1 },
  ).state
  const bound = state.bound - ldaBound([], [], state.components, { alpha, eta: ETA })
  const gamma = state.docTopic
  const totals = toFlat(digamma(gamma.map((g) => g.reduce((a, v) => a + v, 0))))
  const psi = toFlat(digamma(gamma.flat()))
  const stats = new Float64Array(K * V)
  docs.forEach((row, d) => {
    const theta = Array.from({ length: K }, (_, k) => Math.exp((psi[d * K + k] ?? 0) - (totals[d] ?? 0)))
    row.forEach((c, w) => {
      if (c === 0) return
      let z = 0
      for (let k = 0; k < K; k++) z += (theta[k] ?? 0) * (phi[k * V + w] ?? 0)
      for (let k = 0; k < K; k++)
        stats[k * V + w] = (stats[k * V + w] ?? 0) + (c * (theta[k] ?? 0) * (phi[k * V + w] ?? 0)) / z
    })
  })
  return { stats, bound }
}

/** The log prior of the topic chains (up to a constant), β_0 ~ N(0, 10 I) and β_t ~ N(β_(t−1), σ² I). */
function logPrior(beta: Float64Array, T: number, size: number, variance: number): number {
  let s = 0
  for (let i = 0; i < size; i++) s -= (0.5 / START_VARIANCE) * (beta[i] ?? 0) ** 2
  for (let t = 1; t < T; t++)
    for (let i = 0; i < size; i++)
      s -= (0.5 / variance) * ((beta[t * size + i] ?? 0) - (beta[(t - 1) * size + i] ?? 0)) ** 2
  return s
}

/**
 * The negative log posterior of the topic chains given expected counts n [T, K, V]: the words' expected
 * log-likelihood Σ n β − n_tk logsumexp_w β, and the random walk β_t ~ N(β_(t−1), σ² I) from β_0 ~ N(0, 10 I).
 */
function chainObjective(flat: Value, n: Float64Array, T: number, K: number, V: number, variance: number): Value {
  const B = reshape(flat, [T, K * V])
  const b = reshape(flat, [T, K, V])
  const N = reshape(tensor(Array.from(n)), [T, K, V])
  const fit = sub(sum(mul(N, b)), sum(mul(sum(N, 2), logsumexp(b, 2))))
  const first = tensor([Array.from({ length: T }, (_, t) => (t === 0 ? 1 : 0))])
  let prior = mul(0.5 / START_VARIANCE, sum(square(matmul(first, B))))
  if (T > 1) {
    const D = tensor(
      Array.from({ length: T - 1 }, (_, r) =>
        Array.from({ length: T }, (_, t) => (t === r + 1 ? 1 : t === r ? -1 : 0)),
      ),
    )
    prior = add(prior, mul(0.5 / variance, sum(square(matmul(D, B)))))
  }
  return sub(prior, fit)
}

/** MAP variational EM for the dynamic topic model; progress after every step. */
export function dtmRun(input: DtmInput, progress: (f: number) => void): DtmRun {
  const corpus = dtmCorpus(input)
  const T = input.slices
  const K = input.topics
  const V = corpus.vocabulary.length
  const X = countsOf(corpus.documents, V)
  const bySlice = Array.from({ length: T }, (_, t) => X.filter((_, d) => corpus.times[d] === t))
  const tokens = corpus.documents.reduce((a, d) => a + d.length, 0)
  // The start: one static LDA on every document, its topics copied to every slice.
  const g = new Generator(keyFromPath(0, 'lab/dtm-start', input.seed))
  const start = toFlat(g.uniform([K * V])).map((u) => 1 + 0.5 * u)
  const lam = runAlgorithm(
    ldaAlgorithm(
      X,
      Array.from({ length: K }, (_, k) => start.slice(k * V, (k + 1) * V)),
      { docTopicPrior: input.alpha, docInit: 'constant' },
    ),
    { maxSteps: 30 },
  ).state.components
  let beta = new Float64Array(T * K * V)
  for (let t = 0; t < T; t++)
    for (let k = 0; k < K; k++) {
      const row = lam[k] ?? []
      const z = row.reduce((a, v) => a + v, 0)
      for (let w = 0; w < V; w++) beta[(t * K + k) * V + w] = Math.log((row[w] ?? 0) / z)
    }
  const checkpoints: DtmCheckpoint[] = []
  const history = { step: [] as number[], objective: [] as number[], bound: [] as number[] }
  for (let s = 0; ; s++) {
    // E-step at the current chains: every slice's documents against that slice's topics.
    const phi = probabilities(beta, T * K, V)
    const n = new Float64Array(T * K * V)
    let bound = 0
    for (let t = 0; t < T; t++) {
      const docs = bySlice[t] ?? []
      if (docs.length === 0) continue
      const e = sliceEStep(docs, phi.subarray(t * K * V, (t + 1) * K * V), K, V, input.alpha)
      n.set(e.stats, t * K * V)
      bound += e.bound
    }
    history.step.push(s)
    history.bound.push(bound / Math.max(1, tokens))
    history.objective.push(bound + logPrior(beta, T, K * V, input.variance))
    checkpoints.push({ step: s, topicWord: phi })
    progress((s + 1) / (input.steps + 1))
    if (s === input.steps) break
    // M-step: the most probable chains given the expected counts, warm-started at the last ones.
    const result = lbfgs(
      (q) => chainObjective((q as { beta: Value }).beta, n, T, K, V, input.variance),
      { beta: Array.from(beta) },
      {
        maxIterations: 60,
        gradTol: 1e-6 * tokens,
      },
    )
    beta = Float64Array.from(toFlat((result.x as { beta: Value }).beta))
  }
  return { shape: { T, K, V }, steps: input.steps, checkpoints, history }
}
