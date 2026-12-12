/**
 * The recommender run behind RecommendersExplorer, composed from omai-engine calls: implicit feedback with a known
 * taste structure, five recommenders (popularity, item-kNN, BPR matrix factorisation, NCF and a two-tower model),
 * Adam training with the gradient norm clipped at 10, and held-out recall@10 and NDCG@10 after every epoch with a
 * two-dimensional principal-component map of the learned embeddings.
 */

import { valueAndGrad } from 'omai-engine/autodiff'
import { binaryCrossEntropyWithLogits, bpr, crossEntropy } from 'omai-engine/losses'
import { ndcgScore, recallAtK } from 'omai-engine/metrics'
import { embeddingTower, NeuralCF, TwoTower } from 'omai-engine/nn/blocks'
import { svd } from 'omai-engine/numerics/linalg'
import { cdist } from 'omai-engine/numerics/geometry'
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

export type RecommenderKind = 'bpr' | 'two-tower' | 'neural-collaborative-filtering' | 'item-knn' | 'popularity'

/** One evaluated epoch: the epoch and the embedding maps, row-major `[n, 2]` (null for the untrained models). */
export type RecommenderCheckpoint = { epoch: number; userMap: number[] | null; itemMap: number[] | null }

/** The whole run: held-out curves per evaluated epoch and the checkpoints. */
export type RecommenderRun = {
  history: { epoch: number[]; recall: number[]; ndcg: number[] }
  checkpoints: RecommenderCheckpoint[]
}

export type RecommenderInput = { model: RecommenderKind; dimension: number; epochs: number; stepSize: number }

const USERS = 60
const ITEMS = 80
const K = 10
const NEIGHBOURS = 20
const NEGATIVES = 4
const BATCH = 128
const LAMBDA = 1e-2
const TEMPERATURE = 0.1
const HIDDEN = [32]
/** Scores of training items are pushed below every other item (finite, so ranking comparisons stay well defined). */
const SEEN = -1e300

type Data = { train: [number, number][]; test: [number, number][]; seen: Set<number>[] }

/**
 * Implicit feedback with a known latent structure (aifn's `implicitFeedback` defaults): rank-3 user factors around
 * three group centres and item factors around five category centres (centres N(0, 1.2²), spread N(0, 0.6²)), Zipf
 * exposure over a random item order, and 12–24 interactions per user drawn without replacement with probability
 * ∝ exposure · exp(preference / 0.5 + 1.5 · [same category as the previous item]). The last two of each user are held out.
 */
function implicitFeedback(): Data {
  const rank = 3
  const g = new Generator(keyFromPath(0, 'recsys-benchmark'))
  const groups = toArray(g.normal([3, rank], 0, 1.2)) as number[][]
  const categories = toArray(g.normal([5, rank], 0, 1.2)) as number[][]
  const W = toArray(g.normal([USERS, rank], 0, 0.6)) as number[][]
  const V = toArray(g.normal([ITEMS, rank], 0, 0.6)) as number[][]
  W.forEach((w, u) => w.forEach((_, r) => (w[r] += groups[u % 3][r])))
  V.forEach((v, i) => v.forEach((_, r) => (v[r] += categories[i % 5][r])))
  const preference = toArray(mul(matmul(W, transpose(V)), 1 / Math.sqrt(rank))) as number[][]
  const order = toFlat(g.permutation(ITEMS))
  const exposure = new Array<number>(ITEMS)
  order.forEach((i, r) => (exposure[i] = 1 / (r + 1)))
  const lengths = toFlat(g.integers(12, 25, [USERS]))
  const train: [number, number][] = []
  const test: [number, number][] = []
  const seen: Set<number>[] = []
  for (let u = 0; u < USERS; u++) {
    const taken = new Set<number>()
    const sequence: number[] = []
    let previous = -1
    for (let t = 0; t < lengths[u]; t++) {
      const w = preference[u].map((p, i) =>
        taken.has(i) ? 0 : exposure[i] * Math.exp(p / 0.5 + (previous >= 0 && i % 5 === previous % 5 ? 1.5 : 0)),
      )
      const j = toFlat(categorical(g.nextKey(), w, [1]))[0]
      taken.add(j)
      sequence.push(j)
      previous = j
    }
    const cut = Math.max(1, sequence.length - 2)
    sequence.slice(0, cut).forEach((i) => train.push([u, i]))
    sequence.slice(cut).forEach((i) => test.push([u, i]))
    seen.push(new Set(sequence.slice(0, cut)))
  }
  return { train, test, seen }
}

/** Recall@10 and NDCG@10 on the held-out items, training items left out of each user's ranking. */
function evaluate(scores: number[][], data: Data): { recall: number; ndcg: number } {
  const relevance = scores.map(() => new Array<number>(ITEMS).fill(0))
  data.test.forEach(([u, i]) => (relevance[u][i] = 1))
  const ranked = scores.map((row, u) => row.map((s, i) => (data.seen[u].has(i) ? SEEN : s)))
  return {
    recall: recallAtK(relevance, ranked, { k: K }).estimate.value,
    ndcg: ndcgScore(relevance, ranked, { k: K, ignoreTies: true }).estimate.value,
  }
}

/** Rows projected on their first two principal axes, row-major `[n, 2]`. */
function principalMap(rows: Value): number[] {
  const centred = sub(rows, mean(rows, 0, true))
  const vh = svd(centred).vh
  return toFlat(matmul(centred, transpose(take(vh, [0, 1], 0))))
}

/** Training-item counts as every user's scores. */
function popularityScores(data: Data): number[][] {
  const counts = new Array<number>(ITEMS).fill(0)
  data.train.forEach(([, i]) => counts[i]++)
  return Array.from({ length: USERS }, () => [...counts])
}

/**
 * Item-based collaborative filtering: score(u, i) = Σ_j r_uj sim_k(i, j), sim_k the cosine of the two items' user
 * columns when i is among j's 20 most similar items (0 otherwise).
 */
function itemKnnScores(data: Data): number[][] {
  const R = Array.from({ length: USERS }, () => new Array<number>(ITEMS).fill(0))
  data.train.forEach(([u, i]) => (R[u][i] = 1))
  const columns = transpose(R)
  const similarity = (toArray(sub(1, cdist(columns, columns, 'cosine'))) as number[][]).map((row) =>
    row.map((s) => (Number.isFinite(s) ? s : 0)),
  )
  const order = toArray(argsort(mul(similarity, -1), 1)) as number[][]
  const kept = similarity.map((row, j) => {
    const neighbours = new Set(order[j].filter((i) => i !== j).slice(0, NEIGHBOURS))
    return row.map((s, i) => (neighbours.has(i) ? s : 0))
  })
  return toArray(matmul(R, kept)) as number[][]
}

/** A gradient model: initial parameters, training rows, a batch loss, scores and embeddings. */
type Trainable<P> = {
  params: P
  rows: number[][]
  loss: (params: P, batch: number[][]) => Value
  scores: (params: P) => number[][]
  embeddings: (params: P) => { users: Value; items: Value }
}

const l2 = (...blocks: Value[]): Value => blocks.map((b) => sum(square(b))).reduce((acc, s) => add(acc, s))
const column = (batch: number[][], c: number) => batch.map((r) => r[c])

/** Training rows (user, positive, negative) with NEGATIVES unseen items per positive, or labelled (user, item, label) rows. */
function sampledRows(data: Data, g: Generator, pairwise: boolean): number[][] {
  const rows: number[][] = []
  const draws = toFlat(g.uniform([data.train.length * NEGATIVES * 8]))
  let d = 0
  const negative = (u: number) => {
    for (;;) {
      const j = Math.floor((draws[d++ % draws.length] ?? 0) * ITEMS)
      if (!data.seen[u].has(j)) return j
    }
  }
  for (const [u, i] of data.train) {
    if (!pairwise) rows.push([u, i, 1])
    for (let n = 0; n < NEGATIVES; n++) rows.push(pairwise ? [u, i, negative(u)] : [u, negative(u), 0])
  }
  return rows
}

function bprModel(data: Data, dimension: number, g: Generator): Trainable<{ P: Value; Q: Value; b: Value }> {
  type P = { P: Value; Q: Value; b: Value }
  const score = (p: P, u: number[], i: number[]) => add(sum(mul(take(p.P, u, 0), take(p.Q, i, 0)), -1), take(p.b, i, 0))
  return {
    params: {
      P: g.normal([USERS, dimension], 0, 0.1),
      Q: g.normal([ITEMS, dimension], 0, 0.1),
      b: tensor(new Array<number>(ITEMS).fill(0)),
    },
    rows: sampledRows(data, g, true),
    loss: (p, batch) => {
      const [u, i, j] = [column(batch, 0), column(batch, 1), column(batch, 2)]
      // −log σ(s_ui − s_uj), summed, with an L2 penalty on the embeddings the batch touches.
      const penalty = l2(take(p.P, u, 0), take(p.Q, i, 0), take(p.Q, j, 0))
      return add(bpr(score(p, u, i), score(p, u, j), { reduction: 'sum' }), mul(penalty, LAMBDA))
    },
    scores: (p) => toArray(add(matmul(p.P, transpose(p.Q)), p.b)) as number[][],
    embeddings: (p) => ({ users: p.P, items: p.Q }),
  }
}

function ncfModel(data: Data, dimension: number, g: Generator) {
  const model = new NeuralCF(USERS, ITEMS, { gmfDim: dimension, mlpDim: dimension, hidden: HIDDEN, key: g.nextKey() })
  const allUsers = Array.from({ length: USERS }, (_, u) => Array.from({ length: ITEMS }, () => u)).flat()
  const allItems = Array.from({ length: USERS }, () => Array.from({ length: ITEMS }, (_, i) => i)).flat()
  const trainable: Trainable<ReturnType<typeof model.initParams>> = {
    params: model.initParams(g.nextKey()),
    rows: sampledRows(data, g, false),
    loss: (p, batch) => {
      const [u, i] = [column(batch, 0), column(batch, 1)]
      const logits = model.apply(p, { user: u, item: i })
      const penalty = l2(take(model.userEmbeddings(p), u, 0), take(model.itemEmbeddings(p), i, 0))
      return add(binaryCrossEntropyWithLogits(logits, column(batch, 2)), mul(penalty, LAMBDA / batch.length))
    },
    scores: (p) => {
      const flat = toFlat(model.apply(p, { user: allUsers, item: allItems }))
      return Array.from({ length: USERS }, (_, u) => flat.slice(u * ITEMS, (u + 1) * ITEMS))
    },
    embeddings: (p) => ({ users: model.userEmbeddings(p), items: model.itemEmbeddings(p) }),
  }
  return trainable
}

function twoTowerModel(data: Data, dimension: number, g: Generator) {
  const model = new TwoTower(
    embeddingTower(USERS, dimension, HIDDEN, g.nextKey()),
    embeddingTower(ITEMS, dimension, HIDDEN, g.nextKey()),
    { normalise: false, temperature: TEMPERATURE },
  )
  const users = Array.from({ length: USERS }, (_, u) => u)
  const items = Array.from({ length: ITEMS }, (_, i) => i)
  const trainable: Trainable<ReturnType<typeof model.initParams>> = {
    params: model.initParams(g.nextKey()),
    rows: data.train.map(([u, i]) => [u, i]),
    loss: (p, batch) => {
      // Each user's positive is its own item; the batch's other items are its negatives (in-batch softmax).
      const { logits, user, item } = model.apply(p, { user: column(batch, 0), item: column(batch, 1) })
      const penalty = l2(user, item)
      return add(crossEntropy(logits, arange(batch.length)), mul(penalty, LAMBDA / batch.length))
    },
    scores: (p) => toArray(matmul(model.encodeUsers(p, users), transpose(model.encodeItems(p, items)))) as number[][],
    embeddings: (p) => ({ users: model.encodeUsers(p, users), items: model.encodeItems(p, items) }),
  }
  return trainable
}

/** Train one gradient model with Adam (norm clipped at 10) in shuffled minibatches, recording every epoch. */
function train<P>(
  m: Trainable<P>,
  data: Data,
  epochs: number,
  stepSize: number,
  g: Generator,
  progress: (fraction: number) => void,
): RecommenderRun {
  const run: RecommenderRun = { history: { epoch: [], recall: [], ndcg: [] }, checkpoints: [] }
  const record = (epoch: number, params: P) => {
    const r = evaluate(m.scores(params), data)
    const e = m.embeddings(params)
    run.history.epoch.push(epoch)
    run.history.recall.push(r.recall)
    run.history.ndcg.push(r.ndcg)
    run.checkpoints.push({ epoch, userMap: principalMap(e.users), itemMap: principalMap(e.items) })
  }
  const optimiser = chain(clipByGlobalNorm(10), adam({ learningRate: stepSize }))
  let params = m.params
  let state = optimiser.init(params)
  const n = m.rows.length
  const size = Math.min(n, BATCH)
  const perEpoch = Math.max(1, Math.floor(n / size))
  record(0, params)
  for (let epoch = 1; epoch <= epochs; epoch++) {
    const order = toFlat(g.permutation(n))
    for (let b = 0; b < perEpoch; b++) {
      const batch = order.slice(b * size, (b + 1) * size).map((r) => m.rows[r])
      const { grad } = valueAndGrad((p: P) => m.loss(p, batch))(params)
      const next = optimiser.update(grad, state, params)
      state = next.state
      params = applyUpdates(params, next.updates) as P
    }
    record(epoch, params)
    progress(epoch / epochs)
  }
  return run
}

/** Train the chosen recommender on the implicit-feedback benchmark and evaluate it after every epoch. */
export function recommenderRun(input: RecommenderInput, progress: (fraction: number) => void): RecommenderRun {
  const data = implicitFeedback()
  const g = new Generator(keyFromPath(0, 'recommender', 42))
  if (input.model === 'popularity' || input.model === 'item-knn') {
    const r = evaluate(input.model === 'popularity' ? popularityScores(data) : itemKnnScores(data), data)
    progress(1)
    return {
      history: { epoch: [0], recall: [r.recall], ndcg: [r.ndcg] },
      checkpoints: [{ epoch: 0, userMap: null, itemMap: null }],
    }
  }
  if (input.model === 'bpr')
    return train(bprModel(data, input.dimension, g), data, input.epochs, input.stepSize, g, progress)
  if (input.model === 'two-tower')
    return train(twoTowerModel(data, input.dimension, g), data, input.epochs, input.stepSize, g, progress)
  return train(ncfModel(data, input.dimension, g), data, input.epochs, input.stepSize, g, progress)
}
