/**
 * Prototypical networks (Snell, Swersky and Zemel, 2017) on direction classes, composed from omai-engine calls for the
 * few-shot specimen: the embedding is an omai `mlp` (2 → 32 → 32 → 2, tanh) used through `functional`, prototypes are
 * class means of the embedded support points, a query's logits are minus its squared distances to them, and every
 * training episode is one Adam update (`valueAndGrad`, `adam`, `applyUpdates`) of the queries' cross-entropy
 * (`crossEntropy`). Each class of an episode is a direction from the origin (24 evenly spaced slots, jittered), its
 * points at that angle plus Gaussian noise and a radius uniform on [0.3, 3]; every episode draws new classes. The
 * baseline is the same nearest-prototype rule on the raw inputs.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { crossEntropy } from 'omai-engine/losses'
import { functional, mlp, Tanh, type Params } from 'omai-engine/nn'
import { adam, applyUpdates } from 'omai-engine/optim'
import { keyFromPath, normal, uniform } from 'omai-engine/random'
import {
  add,
  item,
  matmul,
  mul,
  neg,
  sub,
  sum,
  square,
  tensor,
  toFlat,
  transpose,
  type Value,
} from 'omai-engine/tensor'

/** One N-way K-shot episode: support and query rows (2 per row, grouped by class) with labels 0, …, N − 1. */
export interface Episode {
  readonly support: { readonly x: number[][]; readonly y: number[] }
  readonly query: { readonly x: number[][]; readonly y: number[] }
}

/** Draw an episode of `ways` direction classes, its keys under `path` (from seed 0). */
export function fewShotEpisode(
  path: readonly (string | number)[],
  options: { ways: number; shots: number; queries: number; angularNoise: number; radius?: readonly [number, number] },
): Episode {
  const { ways, shots, queries, angularNoise } = options
  const [r0, r1] = options.radius ?? [0.3, 3]
  const slotU = toFlat(uniform(keyFromPath(0, ...path, 'slots'), [24]))
  const slots = Array.from({ length: 24 }, (_, i) => i).sort((p, q) => slotU[p] - slotU[q])
  const jitter = toFlat(uniform(keyFromPath(0, ...path, 'jitter'), [ways]))
  const angles = Array.from({ length: ways }, (_, c) => ((slots[c] + 0.5 * (jitter[c] - 0.5)) * 2 * Math.PI) / 24)
  const draw = (name: string, per: number) => {
    const n = ways * per
    const u = toFlat(uniform(keyFromPath(0, ...path, name, 'radius'), [n]))
    const e = toFlat(normal(keyFromPath(0, ...path, name, 'angle'), [n]))
    const x: number[][] = []
    const y: number[] = []
    for (let i = 0; i < n; i++) {
      const c = Math.floor(i / per)
      const r = r0 + (r1 - r0) * u[i]
      const a = angles[c] + angularNoise * e[i]
      x.push([r * Math.cos(a), r * Math.sin(a)])
      y.push(c)
    }
    return { x, y }
  }
  return { support: draw('support', shots), query: draw('query', queries) }
}

/** The averaging matrix A [N, NK]: A·(embedded support rows) is the prototypes. */
function averaging(labels: readonly number[], ways: number): number[][] {
  const counts = new Array<number>(ways).fill(0)
  for (const c of labels) counts[c]++
  return Array.from({ length: ways }, (_, k) => labels.map((c) => (c === k ? 1 / counts[k] : 0)))
}

/** Logits −‖f(x) − c_k‖² of the queries against the prototypes of the support set, differentiable through f. */
export function prototypeLogits(
  embed: (x: Value) => Value,
  support: { readonly x: number[][]; readonly y: readonly number[] },
  query: Value,
  ways: number,
): Value {
  const prototypes = matmul(tensor(averaging(support.y, ways)), embed(tensor(support.x)))
  const q = embed(query)
  // ‖q‖² + ‖c‖² − 2 q cᵀ, [n, N].
  const qq = sum(square(q), 1, true)
  const cc = transpose(sum(square(prototypes), 1, true))
  return neg(sub(add(qq, cc), mul(matmul(q, transpose(prototypes)), 2)))
}

const argmaxRows = (z: ArrayLike<number>, n: number, k: number) =>
  Array.from({ length: n }, (_, i) => {
    let best = 0
    for (let j = 1; j < k; j++) if (z[i * k + j] > z[i * k + best]) best = j
    return best
  })

/** One checkpoint: the demo episode in the embedding and the nearest-prototype map of the input plane. */
export interface PrototypicalCheckpoint {
  readonly episode: number
  /** Embedded support points, row-major NK × 2. */
  readonly support: number[]
  /** Embedded query points, row-major NQ × 2. */
  readonly query: number[]
  /** Prototypes, row-major N × 2. */
  readonly prototypes: number[]
  /** Predicted class of each grid cell, row-major in (y, x). */
  readonly map: number[]
  /** Mean query accuracy over the test episodes. */
  readonly accuracy: number
}

export interface PrototypicalOptions {
  readonly ways: number
  readonly shots: number
  readonly trainWays: number
  readonly angularNoise: number
  readonly episodes: number
  readonly stepSize: number
  readonly seed: number
  readonly queries?: number
  readonly testEpisodes?: number
  readonly grid?: number
  readonly box?: number
  readonly checkpoints?: number
}

export interface PrototypicalRun {
  readonly episodes: number
  readonly done: number
  readonly ways: number
  readonly gridX: number[]
  /** The demo episode in the input plane. */
  readonly demo: Episode
  /** Nearest-prototype map of the raw inputs (the baseline). */
  readonly rawMap: number[]
  readonly rawAccuracy: number
  /** About 200 recorded episodes: the query loss before the update and the query accuracy after it. */
  readonly history: { episode: number[]; loss: number[]; accuracy: number[] }
  readonly checkpoints: PrototypicalCheckpoint[]
}

/**
 * Train a prototypical network episodically and yield the fraction done between episodes; returns the run with its
 * checkpoints (the first at episode 0). Deterministic in the seed.
 */
export function* prototypicalRun(options: PrototypicalOptions): Generator<number, PrototypicalRun> {
  const { ways, shots, trainWays, angularNoise, episodes, stepSize, seed } = options
  const queries = options.queries ?? 5
  const testEpisodes = options.testEpisodes ?? 100
  const grid = options.grid ?? 48
  const box = options.box ?? 3.2
  const every = Math.max(1, Math.round(episodes / (options.checkpoints ?? 20)))
  const recordEvery = Math.max(1, Math.floor(episodes / 200))
  const root = ['lab/prototypical', seed] as const
  const net = functional(mlp([2, 32, 32, 2], { activation: () => new Tanh() }))
  let params: Params = net.init(keyFromPath(0, ...root, 'init'))
  const embedWith = (p: Params) => (x: Value) => net.apply(p, x) as Value
  const identity = (x: Value) => x
  const episode = (name: string, i: number, k: number) =>
    fewShotEpisode([...root, name, i], { ways: k, shots, queries, angularNoise })
  const tests = Array.from({ length: testEpisodes }, (_, i) => episode('test', i, ways))
  const accuracyOn = (embed: (x: Value) => Value, e: Episode, k: number) => {
    const z = toFlat(prototypeLogits(embed, e.support, tensor(e.query.x), k))
    const pred = argmaxRows(z, e.query.y.length, k)
    return pred.reduce((h, p, i) => h + (p === e.query.y[i] ? 1 : 0), 0) / pred.length
  }
  const testAccuracy = (embed: (x: Value) => Value) =>
    tests.reduce((s, e) => s + accuracyOn(embed, e, ways), 0) / tests.length
  const demo = episode('demo', 0, ways)
  const gridX = Array.from({ length: grid }, (_, i) => -box + (2 * box * i) / (grid - 1))
  const cells = tensor(gridX.flatMap((yv) => gridX.map((xv) => [xv, yv])))
  const mapOf = (embed: (x: Value) => Value) =>
    argmaxRows(toFlat(prototypeLogits(embed, demo.support, cells, ways)), grid * grid, ways)
  const checkpoint = (t: number): PrototypicalCheckpoint => {
    const embed = embedWith(params)
    const support = Array.from(toFlat(embed(tensor(demo.support.x))))
    const rows = Array.from({ length: support.length / 2 }, (_, i) => [support[2 * i], support[2 * i + 1]])
    return {
      episode: t,
      support,
      query: Array.from(toFlat(embed(tensor(demo.query.x)))),
      prototypes: Array.from(toFlat(matmul(tensor(averaging(demo.support.y, ways)), tensor(rows)))),
      map: mapOf(embed),
      accuracy: testAccuracy(embed),
    }
  }
  const history = { episode: [] as number[], loss: [] as number[], accuracy: [] as number[] }
  const checkpoints = [checkpoint(0)]
  const rawMap = mapOf(identity)
  const rawAccuracy = testAccuracy(identity)
  const opt = adam({ learningRate: stepSize })
  let state = opt.init(params)
  yield 0
  for (let t = 1; t <= episodes; t++) {
    const e = episode('train', t, trainWays)
    const qx = tensor(e.query.x)
    const qy = tensor(e.query.y, { dtype: 'int32' })
    const f = valueAndGrad((p: Params) => crossEntropy(prototypeLogits(embedWith(p), e.support, qx, trainWays), qy))
    const { value, grad } = f(params)
    const next = opt.update(grad, state, params)
    state = next.state
    params = applyUpdates(params, next.updates) as Params
    if (t % recordEvery === 0 || t === episodes) {
      history.episode.push(t)
      history.loss.push(item(value))
      history.accuracy.push(accuracyOn(embedWith(params), e, trainWays))
    }
    if (t % every === 0 || t === episodes) checkpoints.push(checkpoint(t))
    yield t / episodes
  }
  return { episodes, done: episodes, ways, gridX, demo, rawMap, rawAccuracy, history, checkpoints }
}
