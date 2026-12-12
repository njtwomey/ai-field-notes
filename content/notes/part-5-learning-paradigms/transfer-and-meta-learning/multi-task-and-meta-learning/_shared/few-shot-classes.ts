/**
 * Few-shot classification of synthetic classes for `comparing-few-shot-learning-methods` (FewShotComparison),
 * composed from engine calls. It stands in for the engine's missing episodic runs (OMAI_ENGINE_GAPS.md,
 * multi-task-and-meta-learning-1).
 *
 * Each class has a centre μ_c drawn uniformly in [−3, 3]²; an example is z = μ_c + 0.5 ε in that latent plane. The
 * observed input x ∈ R¹² is a fixed random nonlinear view tanh(A z + b) ∈ R⁶ beside six nuisance coordinates of pure
 * noise (standard deviation 1.5). 64 classes are for meta-training and 20 different ones for meta-testing.
 *
 * Three learners share one embedding network, the engine `mlp` [12, 32, 8] with ReLU units:
 * - `raw`: nearest class mean of the support examples on the raw inputs (no training);
 * - `pretrained`: the network with a linear head is trained by cross-entropy on all 64 meta-training classes (engine
 *   `crossEntropy`, `adam`); at test time the head is dropped and queries go to the nearest support mean in the
 *   8-dimensional embedding (the baseline of Chen et al., 2019 and Tian et al., 2020);
 * - `prototypical`: the network is trained on 5-way 5-shot episodes by the prototypical-network loss, a softmax over
 *   negative squared distances to class means of the embedded support set (Snell et al., 2017).
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { pairwiseDistances } from 'omai-engine/distances'
import { crossEntropy } from 'omai-engine/losses'
import { Linear, mlp, type Params, ReLU } from 'omai-engine/nn'
import { adam, applyUpdates } from 'omai-engine/optim'
import { foldIn, Generator, keyFromPath, permutation } from 'omai-engine/random'
import { matmul, neg, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'

export const TRAIN_CLASSES = 64
export const TEST_CLASSES = 20
const VIEW = 6
const NUISANCE = 6
export const INPUT = VIEW + NUISANCE
const EMBED = 8

export type FewShotMethod = 'raw' | 'pretrained' | 'prototypical'

/** The fixed world: class centres and the nonlinear view. */
function world(seed: number) {
  const g = new Generator(keyFromPath(seed, 31))
  const centres = (toArray(g.uniform([TRAIN_CLASSES + TEST_CLASSES, 2])) as number[][]).map((r) =>
    r.map((v) => 6 * v - 3),
  )
  const A = toArray(g.normal([VIEW, 2])) as number[][]
  const b = toFlat(g.normal([VIEW]))
  return { centres, A, b }
}

type World = ReturnType<typeof world>

/** `n` examples of class `c` (an index into all 84 classes). */
function examples(w: World, c: number, n: number, key: ReturnType<typeof keyFromPath>): number[][] {
  const g = new Generator(key)
  const eps = toArray(g.normal([n, 2])) as number[][]
  const noise = toArray(g.normal([n, NUISANCE])) as number[][]
  const mu = w.centres[c] ?? [0, 0]
  return eps.map((e, i) => {
    const z = [(mu[0] ?? 0) + 0.5 * (e[0] ?? 0), (mu[1] ?? 0) + 0.5 * (e[1] ?? 0)]
    const view = w.A.map((row, j) =>
      Math.tanh((row[0] ?? 0) * (z[0] ?? 0) + (row[1] ?? 0) * (z[1] ?? 0) + (w.b[j] ?? 0)),
    )
    return [...view, ...(noise[i] ?? []).map((v) => 1.5 * v)]
  })
}

/** Logits of a prototype classifier: negative squared distances from the queries to the class means of the support. */
function prototypeLogits(support: Value, ways: number, shots: number, queries: Value): Value {
  // Class means as a matrix product with a [ways, ways·shots] averaging matrix, so gradients flow to the support.
  const avg = tensor(
    Array.from({ length: ways }, (_, c) =>
      Array.from({ length: ways * shots }, (_, j) => (Math.floor(j / shots) === c ? 1 / shots : 0)),
    ),
  )
  return neg(pairwiseDistances(queries, matmul(avg, support), 'sqeuclidean'))
}

/** Options of {@link trainEmbedding}. */
export interface TrainOptions {
  readonly method: 'pretrained' | 'prototypical'
  readonly steps: number
  readonly rate: number
  readonly seed: number
}

const embedder = (seed: number) => mlp([INPUT, 32, EMBED], { activation: () => new ReLU(), key: keyFromPath(seed, 41) })

/** Train the embedding network by one method; returns its parameters. */
export function trainEmbedding(o: TrainOptions, progress?: (f: number) => void): Params {
  const w = world(o.seed)
  const net = embedder(o.seed)
  const head = new Linear(EMBED, TRAIN_CLASSES, { key: keyFromPath(o.seed, 42) })
  type P = { f: Params; h: Params }
  let params: P = { f: net.params, h: head.params }
  const opt = adam({ learningRate: o.rate })
  let state = opt.init(params)
  for (let s = 0; s < o.steps; s++) {
    const key = keyFromPath(o.seed, 43, s)
    let loss: (p: P) => Value
    if (o.method === 'pretrained') {
      // A minibatch of 4 examples from each of 32 random training classes.
      const classes = toFlat(permutation(foldIn(key, 0), TRAIN_CLASSES)).slice(0, 32)
      const x = tensor(classes.flatMap((c, i) => examples(w, c, 4, foldIn(key, 1 + i))))
      const y = tensor(
        classes.flatMap((c) => [c, c, c, c]),
        { dtype: 'int32' },
      )
      loss = (p) => crossEntropy(head.apply(p.h, net.apply(p.f, x)), y)
    } else {
      // A 5-way 5-shot episode with 5 queries per class.
      const classes = toFlat(permutation(foldIn(key, 0), TRAIN_CLASSES)).slice(0, 5)
      const rows = classes.map((c, i) => examples(w, c, 10, foldIn(key, 1 + i)))
      const support = tensor(rows.flatMap((r) => r.slice(0, 5)))
      const queries = tensor(rows.flatMap((r) => r.slice(5)))
      const y = tensor(
        classes.flatMap((_, i) => [i, i, i, i, i]),
        { dtype: 'int32' },
      )
      loss = (p) => crossEntropy(prototypeLogits(net.apply(p.f, support), 5, 5, net.apply(p.f, queries)), y)
    }
    const { grad } = valueAndGrad(loss)(params)
    const u = opt.update(grad, state, params)
    state = u.state
    params = applyUpdates(params, u.updates) as P
    if (progress && (s + 1) % 50 === 0) progress((s + 1) / o.steps)
  }
  return params.f
}

/** Accuracy per test episode of nearest-class-mean classification in an embedding (identity for `raw`). */
export function episodeAccuracies(
  embed: ((x: number[][]) => number[][]) | undefined,
  o: { ways: number; shots: number; episodes: number; queries: number; seed: number },
): number[] {
  const w = world(o.seed)
  return Array.from({ length: o.episodes }, (_, e) => {
    const key = keyFromPath(o.seed, 51, o.ways, o.shots, e)
    const classes = toFlat(permutation(foldIn(key, 0), TEST_CLASSES))
      .slice(0, o.ways)
      .map((c) => TRAIN_CLASSES + c)
    const rows = classes.map((c, i) => examples(w, c, o.shots + o.queries, foldIn(key, 1 + i)))
    const map = embed ?? ((x: number[][]) => x)
    const support = map(rows.flatMap((r) => r.slice(0, o.shots)))
    const queries = map(rows.flatMap((r) => r.slice(o.shots)))
    const logits = toArray(prototypeLogits(tensor(support), o.ways, o.shots, tensor(queries))) as number[][]
    const correct = logits.filter((l, i) => l.indexOf(Math.max(...l)) === Math.floor(i / o.queries)).length
    return correct / logits.length
  })
}

/** The embedding function of trained parameters. */
export function embedding(params: Params, seed: number): (x: number[][]) => number[][] {
  const net = embedder(seed)
  return (x) => toArray(net.apply(params, tensor(x))) as number[][]
}
