/**
 * Deep SVDD (Ruff et al. 2018) and Deep SAD (Ruff et al. 2020) on 2-D data, small enough to train in the browser.
 *
 * The network is an omai-engine `mlp` 2 → H → H → 2 with ReLU hidden layers, He-initialised (`kaimingNormal`), and
 * trained full-batch with the engine's `adam` on gradients from `valueAndGrad`. Training 400 epochs on 150 points
 * takes about 0.1 s, so the figures train on the main thread.
 *
 * Objectives, for embeddings oᵢ = φ(xᵢ; W) and a centre c:
 *   one-class      (1/n) Σ ‖oᵢ − c‖²                                   + (λ/2) Σ ‖Wˡ‖²
 *   soft-boundary  R² + 1/(νn) Σ max(0, ‖oᵢ − c‖² − R²)                  + (λ/2) Σ ‖Wˡ‖²
 *   Deep SAD       1/(n+m) [Σ unlabelled ‖oᵢ − c‖² + η Σ labelled (‖oⱼ − c‖² + ε)⁻¹] + (λ/2) Σ ‖Wˡ‖²
 * Weight decay is a loss term on the weight matrices only, never on biases or a learnable centre.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { rocAucScore } from 'omai-engine/metrics'
import { kaimingNormal, mlp, type Params, type Sequential } from 'omai-engine/nn'
import { adam, applyUpdates } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { add, div, item, mul, relu, sub, sum, tensor, toArray, toFlat, zeros, type Value } from 'omai-engine/tensor'

export type Point = [number, number]
export type Rand = { uniform: () => number; normal: () => number }

/** An engine multilayer perceptron with its parameters. */
export type Net = { module: Sequential; params: Params }

/** A ReLU network with the given widths, He-initialised weights and, when `bias` is set, zero biases. */
export function initNet(sizes: number[], bias: boolean, seed: number): Net {
  const module = mlp(sizes, { bias, key: keyFromPath(seed, 0) })
  const params: Record<string, Params> = {}
  for (let l = 0; l + 1 < sizes.length; l++) {
    const weight = kaimingNormal(keyFromPath(seed, 1, l), [sizes[l + 1], sizes[l]], { nonlinearity: 'relu' })
    // The mlp interleaves Linear layers (even indices) with activations (odd indices).
    params[String(2 * l)] = bias ? { weight, bias: zeros([sizes[l + 1]]) } : { weight }
  }
  return { module, params }
}

/** The embeddings φ(x) of some points. */
export function embed(net: Net, x: readonly Point[]): Point[] {
  if (x.length === 0) return []
  return (toArray(net.module.apply(net.params, tensor(x as Point[]))) as number[][]).map((o): Point => [o[0], o[1]])
}

export const sqDist = (a: Point, b: Point) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2

/** The anomaly scores ‖φ(x) − c‖² of some points. */
export const scores = (net: Net, c: Point, x: readonly Point[]): number[] => embed(net, x).map((o) => sqDist(o, c))

export type Objective =
  | { kind: 'one-class' }
  | { kind: 'soft-boundary'; nu: number }
  | { kind: 'semi-supervised'; eta: number; labelled: Point[] }

export type TrainOptions = {
  objective: Objective
  /** Learn c jointly with the weights: a known cause of hypersphere collapse. */
  learnCentre: boolean
  epochs: number
  lr: number
  weightDecay: number
  /** Keep a snapshot every this many epochs (epoch 0 included). */
  every: number
  /** Epochs before the soft-boundary radius is first updated. */
  warmUp?: number
}

export type Snapshot = { epoch: number; net: Net; c: Point; R: number; loss: number }

/**
 * The centre used by Ruff et al.: the mean of the initial embeddings of the training data, with coordinates near zero
 * pushed out to ±eps, since a zero coordinate can be matched by a unit whose weights are all zero.
 */
export function initialCentre(net: Net, x: Point[], eps = 0.1): Point {
  const c: Point = [0, 0]
  for (const o of embed(net, x)) {
    c[0] += o[0] / x.length
    c[1] += o[1] / x.length
  }
  return c.map((v) => (Math.abs(v) < eps ? (v < 0 ? -eps : eps) : v)) as Point
}

/** The (1 − ν) quantile of the distances ‖oᵢ − c‖, the radius that minimises the soft-boundary objective. */
export function radiusQuantile(d2: number[], nu: number): number {
  const s = d2.map(Math.sqrt).sort((a, b) => a - b)
  const k = Math.min(s.length - 1, Math.max(0, Math.ceil((1 - nu) * s.length) - 1))
  return s[k]
}

export const EPS_SAD = 1e-6

/** The trained quantities: the network's parameters and, when it is learned, the centre. */
type Tree = { net: Params; c?: Value }

/** Full-batch Adam (omai `adam`, gradients by `valueAndGrad`) on the chosen objective, with snapshots every `every` epochs. */
export function train(net0: Net, x: Point[], c0: Point, opt: TrainOptions): Snapshot[] {
  const { module } = net0
  const { objective } = opt
  const labelled = objective.kind === 'semi-supervised' ? objective.labelled : []
  const xs = tensor(x)
  const xl = labelled.length ? tensor(labelled) : null
  const n = x.length
  const denom = n + labelled.length
  const warmUp = opt.warmUp ?? 10
  const fixedCentre = tensor(c0)
  let R = 0

  /** Squared distances ‖φ(z) − c‖² of the rows of z. */
  const distances = (t: Tree, z: Value) => {
    const diff = sub(module.apply(t.net, z), t.c ?? fixedCentre)
    return sum(mul(diff, diff), 1)
  }
  const objectiveOf = (t: Tree): readonly [Value, unknown] => {
    const d = distances(t, xs)
    let loss =
      objective.kind === 'soft-boundary'
        ? add(R * R, div(sum(relu(sub(d, R * R))), objective.nu * n))
        : div(sum(d), denom)
    if (xl && objective.kind === 'semi-supervised') {
      loss = add(loss, div(mul(objective.eta, sum(div(1, add(distances(t, xl), EPS_SAD)))), denom))
    }
    let decay: Value = tensor(0)
    for (const layer of Object.values(t.net) as { weight: Value }[]) {
      decay = add(decay, sum(mul(layer.weight, layer.weight)))
    }
    return [add(loss, mul(opt.weightDecay / 2, decay)), d]
  }
  const step = valueAndGrad<Tree>(objectiveOf, { hasAux: true })
  const optimiser = adam({ learningRate: opt.lr, b1: 0.9, b2: 0.999, eps: 1e-8 })
  let tree: Tree = opt.learnCentre ? { net: net0.params, c: tensor(c0) } : { net: net0.params }
  let state = optimiser.init(tree)
  const snaps: Snapshot[] = []

  for (let t = 0; t <= opt.epochs; t++) {
    const { value, grad, aux } = step(tree)
    if (t % opt.every === 0) {
      const c = tree.c ? toFlat(tree.c) : c0
      snaps.push({ epoch: t, net: { module, params: tree.net }, c: [c[0], c[1]], R, loss: item(value) })
    }
    if (t === opt.epochs) break
    const d2 = Array.from(toFlat(aux as Value))
    const update = optimiser.update(grad, state, tree)
    state = update.state
    tree = applyUpdates(tree, update.updates) as Tree
    // The radius is not a gradient parameter: after the warm-up it is set to its optimum given the weights.
    if (objective.kind === 'soft-boundary' && t + 1 >= warmUp) R = radiusQuantile(d2, objective.nu)
  }
  return snaps
}

/** Area under the ROC curve of scores on normal points (negatives) and anomalies (positives), by omai `rocAucScore`. */
export function auc(normal: number[], anomalous: number[]): number {
  const labels = [...normal.map(() => 0), ...anomalous.map(() => 1)]
  return rocAucScore(labels, [...normal, ...anomalous]).estimate.value
}

export type Shape = 'ring' | 'blobs'

/** Normal training data: a noisy ring of radius 2, or two Gaussian blobs, all away from the origin. */
export function normalData(shape: Shape, n: number, r: Rand): Point[] {
  return Array.from({ length: n }, (_, i) => {
    if (shape === 'ring') {
      const a = 2 * Math.PI * r.uniform()
      const rad = 2 + 0.15 * r.normal()
      return [rad * Math.cos(a), rad * Math.sin(a)] as Point
    }
    const [mx, my] = i % 2 === 0 ? [-1.6, 1.2] : [1.6, 1.4]
    return [mx + 0.4 * r.normal(), my + 0.4 * r.normal()] as Point
  })
}

/** Test anomalies: uniform on the square [−lim, lim]², rejecting points within `gap` of any normal point. */
export function uniformAnomalies(n: number, lim: number, normal: Point[], gap: number, r: Rand): Point[] {
  const out: Point[] = []
  while (out.length < n) {
    const p: Point = [lim * (2 * r.uniform() - 1), lim * (2 * r.uniform() - 1)]
    if (normal.every((q) => sqDist(p, q) > gap * gap)) out.push(p)
  }
  return out
}

/** Scores ‖φ(x) − c‖² on a grid, one batched forward pass: z[i][j] is the score at (axis[j], axis[i]). */
export function scoreGrid(net: Net, c: Point, axis: number[]): number[][] {
  const s = scores(
    net,
    c,
    axis.flatMap((v) => axis.map((u): Point => [u, v])),
  )
  return axis.map((_, i) => s.slice(i * axis.length, (i + 1) * axis.length))
}
