/**
 * Self-supervised pre-training of a one-layer GCN encoder on a two-community graph with noisy node features
 * (omai-engine `makeContextualSbm`), by Deep Graph Infomax, by two-view contrast (GRACE) or by masked feature
 * reconstruction (GraphMAE), then a linear probe on the frozen embeddings with five labels per community. The
 * objectives are the engine's: `dgiLoss` (the sum of the two mean binary cross-entropies, twice the paper's mean over
 * all 2n scores), `graceLoss` (views by `dropEdge` and `maskFeatures`, negatives within and across the views) and
 * `graphMaeLoss` (a learned token, re-masking, the scaled cosine error). Each is trained with `fit`; runs in the stage
 * worker.
 */

import { xy } from 'omai-engine/data'
import { makeContextualSbm } from 'omai-engine/datasets'
import { dgiLoss } from 'omai-engine/losses'
import { Bilinear, fit, GCNConv, graceLoss, graphMaeLoss, Linear, ModuleDict, type Params } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { Generator, type Key, keyFromPath } from 'omai-engine/random'
import { relu, reshape, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'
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

  // GRACE: two views by edge dropping (an edge and its reverse together) and feature masking, a projection head, and
  // the contrastive loss in both directions.
  const grace = (p: Params, key: Key) => {
    const head = (h: Value) =>
      (net.get('projection2') as Linear).apply(
        part(p, 'projection2'),
        relu((net.get('projection1') as Linear).apply(part(p, 'projection1'), h)),
      )
    return graceLoss(
      (features, e) => encode(p, features, e),
      x,
      full,
      head,
      { edgeDrop: input.edgeDrop, featureMask: input.featureMask, undirected: true, temperature: 0.5 },
      key,
    )
  }

  // GraphMAE: replace masked nodes' features by a learned token, re-mask their codes, decode, and score the masked
  // nodes by the scaled cosine error (1 − cos)².
  const graphmae = (p: Params, key: Key) => {
    const token = reshape((net.get('token') as Linear).apply(part(p, 'token'), tensor([[1]])), [FEATURES])
    const decode = (h: Value, e: Value) =>
      (net.get('decoder') as GCNConv).apply(part(p, 'decoder'), { x: h, edgeIndex: e })
    return graphMaeLoss(
      (features, e) => encode(p, features, e),
      decode,
      x,
      full,
      token,
      { maskRate: input.nodeMask },
      key,
    )
  }

  // The untrained encoder's embeddings, taken before fit updates the parameters.
  const random = toArray(encode(net.params, x, full)) as number[][]
  const objective = (p: Params, key: Key) => ({ dgi, grace, graphmae })[input.method](p, key)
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
