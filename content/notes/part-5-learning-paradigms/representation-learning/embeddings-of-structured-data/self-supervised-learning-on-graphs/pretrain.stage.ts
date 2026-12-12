/**
 * Self-supervised pre-training of a one-layer GCN encoder on a two-community graph with noisy node features
 * (omai-engine `makeContextualSbm`), by Deep Graph Infomax, by two-view contrast (GRACE) or by masked feature
 * reconstruction (GraphMAE), then a linear probe on the frozen embeddings with five labels per community. DGI is the
 * engine's `dgiLoss` (the sum of the two mean binary cross-entropies, twice the paper's mean over all 2n scores); GRACE
 * and GraphMAE are composed from omai-engine layers and losses. Each is trained with `fit`; runs in the stage worker.
 */

import { xy } from 'omai-engine/data'
import { makeContextualSbm } from 'omai-engine/datasets'
import { dgiLoss, infoNce } from 'omai-engine/losses'
import { Bilinear, fit, GCNConv, Linear, ModuleDict, type Params } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { Generator, type Key, keyFromPath } from 'omai-engine/random'
import {
  add,
  div,
  matmul,
  mul,
  ones,
  relu,
  sqrt,
  square,
  sub,
  sum,
  tensor,
  toArray,
  toFlat,
  type Value,
} from 'omai-engine/tensor'
import { probeAccuracy } from '../_shared/graphs'
import { principalPlane } from '../_shared/walks'

/** The pre-training objectives. */
export type Method = 'dgi' | 'grace' | 'graphmae'

/** One run: the graph, the objective and its settings. */
export interface PretrainInput {
  readonly method: Method
  /** Distance between the two communities' feature means, in units of the feature noise. */
  readonly mu: number
  /** Edge probability across communities (within: 0.1). */
  readonly pOut: number
  /** GRACE: the share of edges dropped and of feature columns masked in each view. */
  readonly edgeDrop: number
  readonly featureMask: number
  /** GraphMAE: the share of nodes whose features are masked. */
  readonly nodeMask: number
  readonly steps: number
  readonly learningRate: number
  readonly seed: number
}

/** The loss curve, the embeddings and the probe accuracies. */
export interface PretrainResult {
  readonly losses: number[]
  /** The frozen pre-trained embeddings, projected to their first two principal components, `[n, 2]`. */
  readonly plane: number[][]
  readonly labels: number[]
  /** Probe accuracy on the unlabelled nodes, mean over ten draws of five labelled nodes per community. */
  readonly probe: { readonly raw: number; readonly random: number; readonly pretrained: number }
  readonly seconds: number
}

const PER_BLOCK = 50
const FEATURES = 32
const HIDDEN = 16
const SPLITS = 10
const LABELLED = 5

/** Pre-train the encoder with one objective and probe the result. */
export function pretrainGraph(input: PretrainInput, progress: (fraction: number) => void): PretrainResult {
  const g = makeContextualSbm(keyFromPath(input.seed, 0), {
    sizes: [PER_BLOCK, PER_BLOCK],
    pIn: 0.1,
    pOut: input.pOut,
    order: 'blocks',
    features: FEATURES,
    mu: input.mu,
    meanDirection: 'random',
  }).data.graphs[0]
  const edges = g ? (toArray(g.edges) as [number, number][]) : []
  const features = g?.nodeFeatures ? (toArray(g.nodeFeatures) as number[][]) : []
  const labels = g?.nodeLabels ? Array.from(toFlat(g.nodeLabels), Number) : []
  const n = labels.length
  const edgeIndex = (es: readonly (readonly [number, number])[]) =>
    tensor([es.flatMap(([a, b]) => [a, b]), es.flatMap(([a, b]) => [b, a])], { dtype: 'int32' })
  const full = edgeIndex(edges)
  const x = tensor(features)
  const k = (part: number) => keyFromPath(input.seed, 1, part)

  const encoder = new GCNConv(FEATURES, HIDDEN, { key: k(1) })
  const modules: Record<string, GCNConv | Linear | Bilinear> = { encoder }
  if (input.method === 'dgi') modules.discriminator = new Bilinear(HIDDEN, HIDDEN, 1, { key: k(2) })
  if (input.method === 'grace') {
    modules.projection1 = new Linear(HIDDEN, HIDDEN, { key: k(3) })
    modules.projection2 = new Linear(HIDDEN, HIDDEN, { key: k(4) })
  }
  if (input.method === 'graphmae') {
    modules.decoder = new GCNConv(HIDDEN, FEATURES, { key: k(5) })
    modules.token = new Linear(1, FEATURES, { bias: false, key: k(6) })
  }
  const net = new ModuleDict(modules)
  const part = (p: Params, name: string) => p[name] as Params
  const encode = (p: Params, features: Value, e: Value) =>
    relu(encoder.apply(part(p, 'encoder'), { x: features, edgeIndex: e }))

  // Deep Graph Infomax: tell node embeddings of the graph from those of a feature-shuffled copy, given the summary.
  const dgi = (p: Params, key: Key) => {
    const disc = net.get('discriminator') as Bilinear
    return dgiLoss(
      (features, e) => encode(p, features, e),
      x,
      full,
      (h, summary) => disc.apply(part(p, 'discriminator'), [h, summary]),
      key,
    )
  }

  // GRACE: two views by edge dropping and feature masking, a projection head, and InfoNCE in both directions.
  const grace = (p: Params, gen: Generator) => {
    const view = () => {
      const keepEdge = toFlat(gen.uniform([edges.length]))
      const kept = edges.filter((_, i) => keepEdge[i] >= input.edgeDrop)
      const keepColumn = Array.from(toFlat(gen.uniform([FEATURES])), (u) => (u >= input.featureMask ? 1 : 0))
      return encode(p, mul(x, tensor([keepColumn])), edgeIndex(kept.length > 0 ? kept : edges.slice(0, 1)))
    }
    const head = (h: Value) =>
      (net.get('projection2') as Linear).apply(
        part(p, 'projection2'),
        relu((net.get('projection1') as Linear).apply(part(p, 'projection1'), h)),
      )
    const z1 = head(view())
    const z2 = head(view())
    return mul(add(infoNce(z1, z2, { temperature: 0.5 }), infoNce(z2, z1, { temperature: 0.5 })), 0.5)
  }

  // GraphMAE: replace masked nodes' features by a learned token, re-mask their codes, decode, and score the masked
  // nodes by the scaled cosine error (1 − cos)².
  const graphmae = (p: Params, gen: Generator) => {
    const draw = toFlat(gen.uniform([n]))
    const masked: number[] = Array.from({ length: n }, (_, i) => (draw[i] < input.nodeMask ? 1 : 0))
    const m = tensor(masked.map((v) => [v]))
    const keep = sub(ones([n, 1]), m)
    const token = (net.get('token') as Linear).apply(part(p, 'token'), tensor([[1]]))
    const h = encode(p, add(mul(x, keep), mul(m, matmul(ones([n, 1]), token))), full)
    const decoded = (net.get('decoder') as GCNConv).apply(part(p, 'decoder'), { x: mul(h, keep), edgeIndex: full })
    const norm = (a: Value) => sqrt(add(sum(square(a), 1, true), 1e-12))
    const cos = sum(mul(div(decoded, norm(decoded)), div(x, norm(x))), 1, true)
    const count = Math.max(
      1,
      masked.reduce((s, v) => s + v, 0),
    )
    return div(sum(mul(square(sub(ones([n, 1]), cos)), m)), count)
  }

  // The untrained encoder's embeddings, taken before fit updates the parameters.
  const random = toArray(encode(net.params, x, full)) as number[][]
  const objective = (p: Params, key: Key) =>
    input.method === 'dgi' ? dgi(p, key) : { grace, graphmae }[input.method](p, new Generator(key))
  const start = Date.now()
  let done = 0
  const result = fit(net, xy([[0]], [0]), {
    objective: (p, _batch, scope) => {
      done++
      if (done % 20 === 0) progress(Math.min(0.95, done / input.steps))
      return objective(p, scope.key)
    },
    optimizer: adam({ learningRate: input.learningRate }),
    epochs: input.steps,
    key: k(9),
  })
  const seconds = (Date.now() - start) / 1000

  const pretrained = toArray(encode(result.params, x, full)) as number[][]
  const probe = (z: number[][]) => {
    let total = 0
    for (let s = 0; s < SPLITS; s++) {
      const gen = new Generator(keyFromPath(input.seed, 2, s))
      const pick = (block: number) =>
        Array.from(toFlat(gen.permutation(PER_BLOCK)), Number)
          .slice(0, LABELLED)
          .map((i) => i + block * PER_BLOCK)
      total += probeAccuracy(z, labels, [...pick(0), ...pick(1)], 1)
    }
    return total / SPLITS
  }
  return {
    losses: Array.from(result.losses, Number),
    plane: principalPlane(pretrained),
    labels,
    probe: { raw: probe(features), random: probe(random), pretrained: probe(pretrained) },
    seconds,
  }
}
