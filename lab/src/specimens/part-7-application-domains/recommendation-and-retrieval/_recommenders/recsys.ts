/**
 * The recommender showcases' compute, composed from omai-engine calls (TR-6 is a gap: omai has no recommender run or
 * implicit-feedback generator). Implicit feedback with a known taste structure; seven recommenders (popularity, item-
 * and user-kNN, logistic and BPR matrix factorisation, neural collaborative filtering and a two-tower model) trained
 * with Adam and evaluated on held-out items after every epoch; and the feedback loop, four policies retrained on the
 * clicks their own slates produced.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { binaryCrossEntropyWithLogits, bpr, crossEntropy } from 'omai-engine/losses'
import { catalogCoverage, exposureGini, hitRate, ndcgScore, recallAtK } from 'omai-engine/metrics'
import { embeddingTower, NeuralCF, TwoTower } from 'omai-engine/nn/blocks'
import { cdist } from 'omai-engine/numerics/geometry'
import { solve, svd } from 'omai-engine/numerics/linalg'
import { adam, applyUpdates, chain, clipByGlobalNorm } from 'omai-engine/optim'
import { categorical, Generator, keyFromPath } from 'omai-engine/random'
import {
  add,
  arange,
  argsort,
  matmul,
  mean,
  mul,
  square,
  sub,
  sum,
  take,
  tensor,
  toArray,
  toFlat,
  transpose,
  type Value,
} from 'omai-engine/tensor'

// ── Data ─────────────────────────────────────────────────────────────────────────────────────────────────────────────

export interface FeedbackKnobs {
  readonly users: number
  readonly items: number
  /** The Zipf exponent of exposure over a random item order. */
  readonly exposureBias: number
  /** The bonus γ on the log-odds of staying in the previous item's category. */
  readonly stickiness: number
}

export interface FeedbackData {
  readonly users: number
  readonly items: number
  readonly train: [number, number][]
  readonly test: [number, number][]
  readonly seen: Set<number>[]
  readonly held: Set<number>[]
  /** True affinities wᵤᵀvᵢ / √3, [users][items]. */
  readonly preference: number[][]
  /** The category of each item (0–4). */
  readonly category: number[]
}

const RANK = 3
const CATEGORIES = 5
const GROUPS = 3

/**
 * Implicit feedback with a known latent structure: rank-3 user factors around three group centres and item factors
 * around five category centres (centres N(0, 1.2²), spread N(0, 0.6²)), Zipf exposure 1 / rank^bias over a random item
 * order, and 12–24 interactions per user drawn without replacement with probability ∝ exposure · exp(preference / 0.5 +
 * γ · [same category as the previous item]). The last two of each user are held out.
 */
export function implicitFeedback(seed: number, knobs: FeedbackKnobs): FeedbackData {
  const { users: U, items: I } = knobs
  const g = new Generator(keyFromPath(seed, 'implicit-feedback'))
  const groups = toArray(g.normal([GROUPS, RANK], 0, 1.2)) as number[][]
  const centres = toArray(g.normal([CATEGORIES, RANK], 0, 1.2)) as number[][]
  const W = toArray(g.normal([U, RANK], 0, 0.6)) as number[][]
  const V = toArray(g.normal([I, RANK], 0, 0.6)) as number[][]
  W.forEach((w, u) => w.forEach((_, r) => (w[r] = (w[r] ?? 0) + (groups[u % GROUPS]?.[r] ?? 0))))
  V.forEach((v, i) => v.forEach((_, r) => (v[r] = (v[r] ?? 0) + (centres[i % CATEGORIES]?.[r] ?? 0))))
  const preference = toArray(mul(matmul(W, transpose(V)), 1 / Math.sqrt(RANK))) as number[][]
  const order = Array.from(toFlat(g.permutation(I)), Number)
  const exposure = new Array<number>(I).fill(0)
  order.forEach((i, r) => (exposure[i] = 1 / (r + 1) ** knobs.exposureBias))
  const lengths = Array.from(toFlat(g.integers(12, 25, [U])), Number)
  const train: [number, number][] = []
  const test: [number, number][] = []
  const seen: Set<number>[] = []
  const held: Set<number>[] = []
  for (let u = 0; u < U; u++) {
    const taken = new Set<number>()
    const sequence: number[] = []
    let previous = -1
    const length = Math.min(lengths[u] ?? 12, I - 1)
    for (let t = 0; t < length; t++) {
      const w = (preference[u] ?? []).map((p, i) =>
        taken.has(i)
          ? 0
          : (exposure[i] ?? 0) *
            Math.exp(p / 0.5 + (previous >= 0 && i % CATEGORIES === previous % CATEGORIES ? knobs.stickiness : 0)),
      )
      const j = Number(toFlat(categorical(g.nextKey(), w, [1]))[0])
      taken.add(j)
      sequence.push(j)
      previous = j
    }
    const cut = Math.max(1, sequence.length - 2)
    sequence.slice(0, cut).forEach((i) => train.push([u, i]))
    sequence.slice(cut).forEach((i) => test.push([u, i]))
    seen.push(new Set(sequence.slice(0, cut)))
    held.push(new Set(sequence.slice(cut)))
  }
  const category = Array.from({ length: I }, (_, i) => i % CATEGORIES)
  return { users: U, items: I, train, test, seen, held, preference, category }
}

// ── Recommenders ─────────────────────────────────────────────────────────────────────────────────────────────────────

export type RecommenderKind =
  'popularity' | 'item-knn' | 'user-knn' | 'logistic-mf' | 'bpr' | 'neural-collaborative-filtering' | 'two-tower'

export const RECOMMENDERS: readonly { kind: RecommenderKind; name: string; trained: boolean }[] = [
  { kind: 'popularity', name: 'popularity', trained: false },
  { kind: 'item-knn', name: 'item-kNN', trained: false },
  { kind: 'user-knn', name: 'user-kNN', trained: false },
  { kind: 'logistic-mf', name: 'logistic matrix factorisation', trained: true },
  { kind: 'bpr', name: 'BPR matrix factorisation', trained: true },
  { kind: 'neural-collaborative-filtering', name: 'neural collaborative filtering', trained: true },
  { kind: 'two-tower', name: 'two-tower', trained: true },
]

export interface RecommenderInput {
  readonly knobs: FeedbackKnobs
  readonly dataSeed: number
  readonly model: RecommenderKind
  readonly dimension: number
  readonly neighbours: number
  readonly epochs: number
  readonly stepSize: number
  readonly regularisation: number
  readonly k: number
  readonly seed: number
}

/** One evaluated epoch: every user's scores (row-major [users × items]) and the 2-D embedding maps (or null). */
export interface RecommenderCheckpoint {
  readonly epoch: number
  readonly scores: number[]
  readonly userMap: number[] | null
  readonly itemMap: number[] | null
}

export interface RecommenderRun {
  readonly history: {
    epoch: number[]
    recall: number[]
    ndcg: number[]
    hitRate: number[]
    coverage: number[]
    loss: number[]
  }
  readonly checkpoints: RecommenderCheckpoint[]
}

const NEGATIVES = 4
const BATCH = 128
const TEMPERATURE = 0.1
const HIDDEN = [32]
/** Scores of training items are pushed below every other item (finite, so ranking comparisons stay well defined). */
const SEEN = -1e300

/** The k best unseen items of one user's scores. */
export function topK(scores: ArrayLike<number>, k: number, seen: ReadonlySet<number>): number[] {
  const items = Array.from({ length: scores.length }, (_, i) => i).filter((i) => !seen.has(i))
  items.sort((a, b) => (scores[b] ?? 0) - (scores[a] ?? 0) || a - b)
  return items.slice(0, k)
}

/** Held-out recall, NDCG and hit rate at k, and the catalogue coverage of the top-k lists. */
function evaluate(scores: number[][], data: FeedbackData, k: number) {
  const relevance = scores.map(() => new Array<number>(data.items).fill(0))
  data.test.forEach(([u, i]) => ((relevance[u] ?? [])[i] = 1))
  const ranked = scores.map((row, u) => row.map((s, i) => (data.seen[u]?.has(i) ? SEEN : s)))
  const lists = scores.map((row, u) => topK(row, k, data.seen[u] ?? new Set()))
  return {
    recall: recallAtK(relevance, ranked, { k }).estimate.value,
    ndcg: ndcgScore(relevance, ranked, { k, ignoreTies: true }).estimate.value,
    hitRate: hitRate(relevance, ranked, { k }).estimate.value,
    coverage: catalogCoverage(lists, data.items).estimate.value,
  }
}

/** Rows projected on their first two principal axes, row-major [n, 2]. */
function principalMap(rows: Value): number[] {
  const centred = sub(rows, mean(rows, 0, true))
  const vh = svd(centred).vh
  return Array.from(toFlat(matmul(centred, transpose(take(vh, [0, 1], 0)))), Number)
}

function interactions(data: FeedbackData): number[][] {
  const R = Array.from({ length: data.users }, () => new Array<number>(data.items).fill(0))
  data.train.forEach(([u, i]) => ((R[u] ?? [])[i] = 1))
  return R
}

function popularityScores(data: FeedbackData): number[][] {
  const counts = new Array<number>(data.items).fill(0)
  data.train.forEach(([, i]) => (counts[i] = (counts[i] ?? 0) + 1))
  return Array.from({ length: data.users }, () => [...counts])
}

/** Cosine similarities of the rows, each row keeping only its `neighbours` most similar other rows. */
function knnSimilarity(rows: number[][], neighbours: number): number[][] {
  const similarity = (toArray(sub(1, cdist(rows, rows, 'cosine'))) as number[][]).map((row) =>
    row.map((s) => (Number.isFinite(s) ? s : 0)),
  )
  const order = toArray(argsort(mul(similarity, -1), 1)) as number[][]
  return similarity.map((row, j) => {
    const kept = new Set((order[j] ?? []).filter((i) => i !== j).slice(0, neighbours))
    return row.map((s, i) => (kept.has(i) ? s : 0))
  })
}

/** Item-based CF: score(u, i) = Σ_j r_uj sim_k(j, i). User-based: score(u, i) = Σ_v sim_k(u, v) r_vi. */
function knnScores(data: FeedbackData, neighbours: number, by: 'item' | 'user'): number[][] {
  const R = interactions(data)
  if (by === 'item')
    return toArray(matmul(R, knnSimilarity(toArray(transpose(R)) as number[][], neighbours))) as number[][]
  return toArray(matmul(knnSimilarity(R, neighbours), R)) as number[][]
}

/** A gradient model: initial parameters, training rows, a batch loss, scores and embeddings. */
type Trainable<P> = {
  params: P
  rows: number[][]
  /** Whether the loss sums over the batch (else it averages). */
  summed?: boolean
  loss: (params: P, batch: number[][]) => Value
  scores: (params: P) => number[][]
  embeddings: (params: P) => { users: Value; items: Value }
}

const l2 = (...blocks: Value[]): Value => blocks.map((b) => sum(square(b))).reduce((acc, s) => add(acc, s))
const column = (batch: number[][], c: number) => batch.map((r) => r[c] ?? 0)

/** Rows (user, positive, negative) with NEGATIVES unseen items per positive, or labelled (user, item, label) rows. */
function sampledRows(data: FeedbackData, g: Generator, pairwise: boolean): number[][] {
  const rows: number[][] = []
  const draws = toFlat(g.uniform([data.train.length * NEGATIVES * 8]))
  let d = 0
  const negative = (u: number) => {
    for (let tries = 0; tries < 10_000; tries++) {
      const j = Math.floor(Number(draws[d++ % draws.length] ?? 0) * data.items)
      if (!data.seen[u]?.has(j)) return j
    }
    return 0
  }
  for (const [u, i] of data.train) {
    if (!pairwise) rows.push([u, i, 1])
    for (let n = 0; n < NEGATIVES; n++) rows.push(pairwise ? [u, i, negative(u)] : [u, negative(u), 0])
  }
  return rows
}

type Factors = { P: Value; Q: Value; b: Value }

/** Matrix factorisation with an item bias: BPR's pairwise loss or logistic loss on labelled rows. */
function mfModel(
  data: FeedbackData,
  dimension: number,
  lambda: number,
  g: Generator,
  pairwise: boolean,
): Trainable<Factors> {
  const score = (p: Factors, u: number[], i: number[]) =>
    add(sum(mul(take(p.P, u, 0), take(p.Q, i, 0)), -1), take(p.b, i, 0))
  return {
    params: {
      P: g.normal([data.users, dimension], 0, 0.1),
      Q: g.normal([data.items, dimension], 0, 0.1),
      b: tensor(new Array<number>(data.items).fill(0)),
    },
    rows: sampledRows(data, g, pairwise),
    summed: pairwise,
    loss: (p, batch) => {
      const [u, i, j] = [column(batch, 0), column(batch, 1), column(batch, 2)]
      if (pairwise) {
        // −log σ(s_ui − s_uj), summed, with an L2 penalty on the embeddings the batch touches.
        const penalty = l2(take(p.P, u, 0), take(p.Q, i, 0), take(p.Q, j, 0))
        return add(bpr(score(p, u, i), score(p, u, j), { reduction: 'sum' }), mul(penalty, lambda))
      }
      const penalty = l2(take(p.P, u, 0), take(p.Q, i, 0))
      return add(binaryCrossEntropyWithLogits(score(p, u, i), j), mul(penalty, lambda / batch.length))
    },
    scores: (p) => toArray(add(matmul(p.P, transpose(p.Q)), p.b)) as number[][],
    embeddings: (p) => ({ users: p.P, items: p.Q }),
  }
}

function ncfModel(data: FeedbackData, dimension: number, lambda: number, g: Generator) {
  const { users: U, items: I } = data
  const model = new NeuralCF(U, I, { gmfDim: dimension, mlpDim: dimension, hidden: HIDDEN, key: g.nextKey() })
  const allUsers = Array.from({ length: U }, (_, u) => Array.from({ length: I }, () => u)).flat()
  const allItems = Array.from({ length: U }, () => Array.from({ length: I }, (_, i) => i)).flat()
  const trainable: Trainable<ReturnType<typeof model.initParams>> = {
    params: model.initParams(g.nextKey()),
    rows: sampledRows(data, g, false),
    loss: (p, batch) => {
      const [u, i] = [column(batch, 0), column(batch, 1)]
      const logits = model.apply(p, { user: u, item: i })
      const penalty = l2(take(model.userEmbeddings(p), u, 0), take(model.itemEmbeddings(p), i, 0))
      return add(binaryCrossEntropyWithLogits(logits, column(batch, 2)), mul(penalty, lambda / batch.length))
    },
    scores: (p) => {
      const flat = Array.from(toFlat(model.apply(p, { user: allUsers, item: allItems })), Number)
      return Array.from({ length: U }, (_, u) => flat.slice(u * I, (u + 1) * I))
    },
    embeddings: (p) => ({ users: model.userEmbeddings(p), items: model.itemEmbeddings(p) }),
  }
  return trainable
}

function twoTowerModel(data: FeedbackData, dimension: number, lambda: number, g: Generator) {
  const { users: U, items: I } = data
  const model = new TwoTower(
    embeddingTower(U, dimension, HIDDEN, g.nextKey()),
    embeddingTower(I, dimension, HIDDEN, g.nextKey()),
    { normalise: false, temperature: TEMPERATURE },
  )
  const users = Array.from({ length: U }, (_, u) => u)
  const items = Array.from({ length: I }, (_, i) => i)
  const trainable: Trainable<ReturnType<typeof model.initParams>> = {
    params: model.initParams(g.nextKey()),
    rows: data.train.map(([u, i]) => [u, i]),
    loss: (p, batch) => {
      // Each user's positive is its own item; the batch's other items are its negatives (in-batch softmax).
      const { logits, user, item } = model.apply(p, { user: column(batch, 0), item: column(batch, 1) })
      return add(crossEntropy(logits, arange(batch.length)), mul(l2(user, item), lambda / batch.length))
    },
    scores: (p) => toArray(matmul(model.encodeUsers(p, users), transpose(model.encodeItems(p, items)))) as number[][],
    embeddings: (p) => ({ users: model.encodeUsers(p, users), items: model.encodeItems(p, items) }),
  }
  return trainable
}

const emptyRun = (): RecommenderRun => ({
  history: { epoch: [], recall: [], ndcg: [], hitRate: [], coverage: [], loss: [] },
  checkpoints: [],
})

function record(
  run: RecommenderRun,
  epoch: number,
  scores: number[][],
  data: FeedbackData,
  k: number,
  loss: number,
  maps: { users: Value; items: Value } | null,
) {
  const r = evaluate(scores, data, k)
  run.history.epoch.push(epoch)
  run.history.recall.push(r.recall)
  run.history.ndcg.push(r.ndcg)
  run.history.hitRate.push(r.hitRate)
  run.history.coverage.push(r.coverage)
  run.history.loss.push(loss)
  run.checkpoints.push({
    epoch,
    scores: scores.flat(),
    userMap: maps ? principalMap(maps.users) : null,
    itemMap: maps ? principalMap(maps.items) : null,
  })
}

/** Train one gradient model with Adam (norm clipped at 10) in shuffled minibatches, recording every epoch. */
function train<P>(
  m: Trainable<P>,
  data: FeedbackData,
  input: RecommenderInput,
  g: Generator,
  progress: (fraction: number) => void,
): RecommenderRun {
  const run = emptyRun()
  const optimiser = chain(clipByGlobalNorm(10), adam({ learningRate: input.stepSize }))
  let params = m.params
  let state = optimiser.init(params)
  const n = m.rows.length
  const size = Math.min(n, BATCH)
  const perEpoch = Math.max(1, Math.floor(n / size))
  record(run, 0, m.scores(params), data, input.k, Number.NaN, m.embeddings(params))
  for (let epoch = 1; epoch <= input.epochs; epoch++) {
    const order = Array.from(toFlat(g.permutation(n)), Number)
    let total = 0
    for (let b = 0; b < perEpoch; b++) {
      const batch = order.slice(b * size, (b + 1) * size).map((r) => m.rows[r] ?? [])
      const { value, grad } = valueAndGrad((p: P) => m.loss(p, batch))(params)
      total += Number(toFlat(value)[0] ?? 0) / (m.summed ? batch.length : 1)
      const next = optimiser.update(grad, state, params)
      state = next.state
      params = applyUpdates(params, next.updates) as P
    }
    record(run, epoch, m.scores(params), data, input.k, total / perEpoch, m.embeddings(params))
    progress(epoch / input.epochs)
  }
  return run
}

/** Train the chosen recommender on implicit feedback and evaluate it on the held-out items after every epoch. */
export function recommenderRun(input: RecommenderInput, progress: (fraction: number) => void): RecommenderRun {
  const data = implicitFeedback(input.dataSeed, input.knobs)
  const g = new Generator(keyFromPath(input.seed, 'recommender'))
  const lambda = input.regularisation
  switch (input.model) {
    case 'popularity':
    case 'item-knn':
    case 'user-knn': {
      const scores =
        input.model === 'popularity'
          ? popularityScores(data)
          : knnScores(data, input.neighbours, input.model === 'item-knn' ? 'item' : 'user')
      const run = emptyRun()
      record(run, 0, scores, data, input.k, Number.NaN, null)
      progress(1)
      return run
    }
    case 'logistic-mf':
      return train(mfModel(data, input.dimension, lambda, g, false), data, input, g, progress)
    case 'bpr':
      return train(mfModel(data, input.dimension, lambda, g, true), data, input, g, progress)
    case 'two-tower':
      return train(twoTowerModel(data, input.dimension, lambda, g), data, input, g, progress)
    case 'neural-collaborative-filtering':
      return train(ncfModel(data, input.dimension, lambda, g), data, input, g, progress)
  }
}

// ── The feedback loop ────────────────────────────────────────────────────────────────────────────────────────────────

export type FeedbackPolicy = 'popularity' | 'matrix-factorisation' | 'random' | 'oracle'
export const FEEDBACK_POLICIES: readonly FeedbackPolicy[] = ['popularity', 'matrix-factorisation', 'random', 'oracle']

export interface FeedbackInput {
  readonly users: number
  readonly items: number
  readonly rounds: number
  readonly slate: number
  readonly exploration: number
  readonly seed: number
}

export interface FeedbackRun {
  readonly rounds: number
  /** Per policy: the exposure Gini and the expected click-through per round, and every item's exposure at the end. */
  readonly policies: Record<FeedbackPolicy, { gini: number[]; ctr: number[]; exposure: number[] }>
}

const ALS_DIMENSION = 8
const ALS_ALPHA = 10
const ALS_LAMBDA = 0.1

/** One sweep of implicit ALS (Hu, Koren and Volinsky 2008): each row's factors solve a d × d ridge system. */
function alsSweep(C: number[][], Y: number[][]): number[][] {
  const d = Y[0]?.length ?? 0
  return C.map((row) => {
    const A = Array.from({ length: d }, (_, a) =>
      Array.from({ length: d }, (_, b): number => (a === b ? ALS_LAMBDA : 0)),
    )
    const rhs = new Array<number>(d).fill(0)
    row.forEach((c, i) => {
      const y = Y[i] ?? []
      const conf = 1 + ALS_ALPHA * c
      const pref = c > 0 ? 1 : 0
      for (let a = 0; a < d; a++) {
        rhs[a] = (rhs[a] ?? 0) + conf * pref * (y[a] ?? 0)
        const Aa = A[a] ?? []
        for (let b = 0; b < d; b++) Aa[b] = (Aa[b] ?? 0) + conf * (y[a] ?? 0) * (y[b] ?? 0)
      }
    })
    return Array.from(toFlat(solve(A, rhs, { assume: 'spd' })), Number)
  })
}

/** Four policies retrained each round on the clicks their own slates produced; users click with σ(2 wᵤᵀvᵢ/√3 − 2). */
export function feedbackLoop(input: FeedbackInput, progress: (fraction: number) => void): FeedbackRun {
  const data = implicitFeedback(input.seed, {
    users: input.users,
    items: input.items,
    exposureBias: 1,
    stickiness: 1.5,
  })
  const { users: U, items: I } = data
  const prob = data.preference.map((row) => row.map((p) => 1 / (1 + Math.exp(-(2 * p - 2)))))
  const g = new Generator(keyFromPath(input.seed, 'feedback-loop'))
  const K = Math.min(input.slate, I)
  const explore = Math.round(input.exploration * K)
  const firstSlate = Array.from(toFlat(g.permutation(I)), Number).slice(0, K)
  const out = {} as FeedbackRun['policies']
  FEEDBACK_POLICIES.forEach((policy, index) => {
    const pg = new Generator(keyFromPath(input.seed, 'feedback-loop', index))
    const clicks = Array.from({ length: U }, () => new Array<number>(I).fill(0))
    const clicked = Array.from({ length: U }, () => new Set<number>())
    const exposure = new Array<number>(I).fill(0)
    const slates: number[][] = []
    const gini: number[] = []
    const ctr: number[] = []
    let X = toArray(pg.normal([U, ALS_DIMENSION], 0, 0.1)) as number[][]
    let Y = toArray(pg.normal([I, ALS_DIMENSION], 0, 0.1)) as number[][]
    for (let round = 0; round <= input.rounds; round++) {
      let scores: (u: number) => number[]
      if (policy === 'popularity') {
        const counts = new Array<number>(I).fill(0)
        clicks.forEach((row) => row.forEach((c, i) => (counts[i] = (counts[i] ?? 0) + c)))
        scores = () => counts
      } else if (policy === 'matrix-factorisation') {
        for (let sweep = 0; sweep < 2; sweep++) {
          X = alsSweep(clicks, Y)
          Y = alsSweep(toArray(transpose(clicks)) as number[][], X)
        }
        const S = toArray(matmul(X, transpose(Y))) as number[][]
        scores = (u) => S[u] ?? []
      } else if (policy === 'random') {
        const S = toArray(pg.uniform([U, I])) as number[][]
        scores = (u) => S[u] ?? []
      } else scores = (u) => prob[u] ?? []
      const noise = toArray(pg.uniform([U, I])) as number[][]
      const draws = toArray(pg.uniform([U, K])) as number[][]
      let expected = 0
      for (let u = 0; u < U; u++) {
        let slate: number[]
        if (round === 0) slate = [...firstSlate]
        else {
          slate = topK(scores(u), K - explore, clicked[u] ?? new Set())
          if (explore > 0) {
            const taken = new Set([...slate, ...(clicked[u] ?? [])])
            const pool = topK(noise[u] ?? [], explore, taken)
            slate.push(...pool)
          }
        }
        slates.push(slate)
        slate.forEach((i, s) => {
          exposure[i] = (exposure[i] ?? 0) + 1
          const p = prob[u]?.[i] ?? 0
          expected += p
          if ((draws[u]?.[s] ?? 1) < p) {
            ;(clicks[u] ?? [])[i] = ((clicks[u] ?? [])[i] ?? 0) + 1
            clicked[u]?.add(i)
          }
        })
      }
      gini.push(exposureGini(slates, I).estimate.value)
      ctr.push(expected / Math.max(1, U * K))
      progress((index + round / Math.max(1, input.rounds)) / FEEDBACK_POLICIES.length)
    }
    out[policy] = { gini, ctr, exposure }
  })
  return { rounds: input.rounds, policies: out }
}
