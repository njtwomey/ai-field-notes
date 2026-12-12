/**
 * The inductive GraphSAGE study of the GraphSAGE note: a two-layer GraphSAGE network with mean aggregation is trained
 * with freshly sampled neighbourhoods on one contextual stochastic block model graph, then embeds the nodes of a second
 * graph drawn from the same model that it never saw, at a range of test-time fan-outs. A multilayer perceptron of the
 * same width on the node features alone is the baseline. Run in the site's stage worker.
 */
import { xy } from 'omai-engine/data'
import { makeContextualSbm } from 'omai-engine/datasets'
import { graph, neighbourSample, type Graph } from 'omai-engine/graph'
import { crossEntropy } from 'omai-engine/losses'
import { fit, mlp, ModuleDict, SAGEConv, type Params } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { keyFromPath, type Key } from 'omai-engine/random'
import { argmax, relu, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'

/** The test-time fan-outs of the sweep; the full neighbourhood is reported separately. */
export const FANOUTS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16]
/** Sample draws per test fan-out. */
const DRAWS = 8

/** The knobs of one run. */
export interface SageStudyInput {
  /** Nodes in each of the two communities of each graph. */
  readonly block: number
  readonly pIn: number
  readonly pOut: number
  /** The length of each community's feature mean (μ); the noise is unit Gaussian. */
  readonly signal: number
  readonly features: number
  readonly hidden: number
  /** Neighbours sampled per node and layer during training. */
  readonly trainFanout: number
  readonly steps: number
  readonly stepSize: number
  readonly seed: number
}

/** What the figure draws. */
export interface SageStudyResult {
  readonly fanouts: number[]
  /** Test accuracy on the unseen graph at each fan-out: mean, lowest and highest over the draws. */
  readonly accuracy: number[]
  readonly lowest: number[]
  readonly highest: number[]
  /** The share of unseen nodes whose predicted class differs between two draws, at each fan-out. */
  readonly flips: number[]
  /** Test accuracy with every neighbour aggregated. */
  readonly full: number
  /** Test accuracy of the features-only perceptron. */
  readonly featuresOnly: number
  /** Training-graph accuracy with every neighbour. */
  readonly train: number
  readonly losses: number[]
  /** Mean degree and edge homophily of the unseen graph. */
  readonly degree: number
  readonly homophily: number
}

interface NodeGraph {
  readonly g: Graph
  readonly x: Value
  readonly y: number[]
  readonly edges: [number, number][]
}

/** One graph of the block model, as an engine graph with its features and labels. */
function drawGraph(input: SageStudyInput, part: number): NodeGraph {
  const data = makeContextualSbm(keyFromPath(0, input.seed, part), {
    sizes: [input.block, input.block],
    pIn: input.pIn,
    pOut: input.pOut,
    features: input.features,
    mu: input.signal,
    meanDirection: 'axis',
  }).data.graphs[0]
  const n = data?.nNodes ?? 0
  const edges = data ? (toArray(data.edges) as [number, number][]) : []
  return {
    g: graph(edges, { nodes: n }),
    x: data?.nodeFeatures ?? tensor([[0]]),
    y: data?.nodeLabels ? Array.from(toFlat(data.nodeLabels), Number) : [],
    edges,
  }
}

/**
 * Logits of every node from sampled neighbourhoods. GraphSAGE samples from the targets outwards: hop 0 draws the
 * targets' neighbours (used by the last layer), hop 1 the neighbours of every node reached so far (used by the first).
 * A fan-out of -1 takes every neighbour.
 */
function logits(net: ModuleDict<SAGEConv>, params: Params, data: NodeGraph, fanout: number, key: Key): Value {
  const all = data.y.map((_, i) => i)
  const sample = neighbourSample(data.g, all, [fanout, fanout], key)
  const index = (h: number) => [sample.hops[h]?.src ?? [], sample.hops[h]?.dst ?? []]
  const h1 = relu(net.get('conv1').apply(params['conv1'] as Params, { x: data.x, edgeIndex: index(1) }))
  return net.get('conv2').apply(params['conv2'] as Params, { x: h1, edgeIndex: index(0) })
}

/** Predicted classes from logits [n, 2]. */
const predict = (z: Value) => Array.from(toFlat(argmax(z, 1)), Number)
const accuracyOf = (pred: readonly number[], y: readonly number[]) =>
  y.length ? pred.filter((p, i) => p === y[i]).length / y.length : 0

/** Trains on one graph and evaluates on an unseen one at each fan-out. */
export function runSageStudy(input: SageStudyInput, progress: (fraction: number) => void): SageStudyResult {
  const trainGraph = drawGraph(input, 1)
  const testGraph = drawGraph(input, 2)
  const rows = xy(
    trainGraph.y.map((_, i) => [i]),
    trainGraph.y,
  )
  const targets = tensor(trainGraph.y, { dtype: 'int32' })
  const net = new ModuleDict({
    conv1: new SAGEConv(input.features, input.hidden, { key: keyFromPath(0, input.seed, 3, 1) }),
    conv2: new SAGEConv(input.hidden, 2, { key: keyFromPath(0, input.seed, 3, 2) }),
  })
  let calls = 0
  const run = fit(net, rows, {
    // Each step draws a fresh sample of S neighbours per node and layer from the step's key.
    objective: (params, _batch, scope) => {
      calls++
      if (calls % 20 === 0) progress(Math.min(0.85, (0.85 * calls) / input.steps))
      return crossEntropy(logits(net, params as Params, trainGraph, input.trainFanout, scope.key), targets)
    },
    optimizer: adam({ learningRate: input.stepSize }),
    epochs: input.steps,
    key: keyFromPath(0, input.seed, 4),
  })
  const params = run.params

  const evalKey = (s: number, d: number) => keyFromPath(0, input.seed, 5, s, d)
  const full = accuracyOf(predict(logits(net, params, testGraph, -1, evalKey(0, 0))), testGraph.y)
  const train = accuracyOf(predict(logits(net, params, trainGraph, -1, evalKey(0, 0))), trainGraph.y)
  const accuracy: number[] = []
  const lowest: number[] = []
  const highest: number[] = []
  const flips: number[] = []
  FANOUTS.forEach((S, s) => {
    const preds = Array.from({ length: DRAWS }, (_, d) => predict(logits(net, params, testGraph, S, evalKey(s + 1, d))))
    const accs = preds.map((p) => accuracyOf(p, testGraph.y))
    accuracy.push(accs.reduce((a, b) => a + b, 0) / DRAWS)
    lowest.push(Math.min(...accs))
    highest.push(Math.max(...accs))
    let differ = 0
    for (let d = 1; d < DRAWS; d++)
      differ += preds[d].filter((c, i) => c !== preds[d - 1][i]).length / Math.max(1, preds[d].length)
    flips.push(differ / (DRAWS - 1))
  })
  progress(0.9)

  // The baseline: a perceptron of the same width on the features alone.
  const perceptron = mlp([input.features, input.hidden, 2], { key: keyFromPath(0, input.seed, 6) })
  fit(perceptron, xy(toArray(trainGraph.x) as number[][], trainGraph.y), {
    loss: (z, t) => crossEntropy(z, t),
    optimizer: adam({ learningRate: input.stepSize }),
    epochs: input.steps,
    key: keyFromPath(0, input.seed, 7),
  })
  const featuresOnly = accuracyOf(predict(perceptron.forward(testGraph.x)), testGraph.y)

  const n = testGraph.y.length
  const homophily = testGraph.edges.length
    ? testGraph.edges.filter(([a, b]) => testGraph.y[a] === testGraph.y[b]).length / testGraph.edges.length
    : NaN
  progress(1)
  return {
    fanouts: FANOUTS,
    accuracy,
    lowest,
    highest,
    flips,
    full,
    featuresOnly,
    train,
    losses: [...run.losses],
    degree: n ? (2 * testGraph.edges.length) / n : 0,
    homophily,
  }
}
