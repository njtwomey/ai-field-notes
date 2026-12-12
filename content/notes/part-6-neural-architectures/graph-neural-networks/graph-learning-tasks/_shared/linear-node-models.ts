/**
 * Linear node classifiers on three views of a contextual stochastic block model, the experiment shared by the
 * heterophily and benchmark notes. Each view is a fixed propagation of the node features (engine `propagate`), and each
 * classifier is the engine's logistic regression fitted on the labelled nodes, so a whole sweep over homophily runs in
 * a fraction of a second:
 *
 * - `features`: the node's own features $\xvec_v$, a model that ignores the edges (the linear stand-in for an MLP);
 * - `gcn`: the mean over the node and its neighbours, $\frac{1}{d_v + 1}(\xvec_v + \sum_{u \in \Ncal(v)} \xvec_u)$, one
 *   linear graph convolution with self-loops (SGC with one hop, mean normalisation);
 * - `ego-neighbour`: the concatenation $[\xvec_v, \frac{1}{d_v}\sum_{u \in \Ncal(v)} \xvec_u]$, which keeps the node's
 *   own features apart from its neighbours' (H2GCN's first design).
 *
 * The graph itself is the engine's contextual block model (`makeContextualSbm`: given p_in and p_out, blocks in
 * order, class means signal · e_y along the axes).
 */
import { blockModelProbabilities, makeContextualSbm } from 'omai-engine/datasets'
import { graph, propagate, type Graph } from 'omai-engine/graph'
import { linearModel } from 'omai-engine/linear'
import { ndtr } from 'omai-engine/numerics/special'
import { Generator, type Key, keyFromPath } from 'omai-engine/random'
import { concat, take, toArray, toFlat, type Tensor, type Value } from 'omai-engine/tensor'

export const VIEWS = ['features', 'gcn', 'ego-neighbour'] as const
export type View = (typeof VIEWS)[number]
export const VIEW_NAMES: Record<View, string> = {
  features: 'features only (no edges)',
  gcn: 'mean with self-loop (GCN)',
  'ego-neighbour': 'ego and neighbours apart (H2GCN)',
}

/** One drawn graph: the undirected graph, the node-by-feature matrix and the class of every node. */
export type BlockModel = { graph: Graph; x: Tensor; y: number[] }

/** The mean of each node's neighbours' features (a zero row for a node without neighbours). */
export function neighbourMean(d: BlockModel): Value {
  return propagate(d.graph, d.x, { kind: 'rw', selfLoops: false })
}

/** The three feature views of a graph's nodes, each a node-by-feature matrix. */
export function views(d: BlockModel): Record<View, Value> {
  return {
    features: d.x,
    gcn: propagate(d.graph, d.x, { kind: 'rw', selfLoops: true }),
    'ego-neighbour': concat([d.x, neighbourMean(d)], 1),
  }
}

/** `perClass` labelled nodes of each class, drawn at random, and the rest as test nodes. */
export function labelledSplit(
  s: Generator,
  y: readonly number[],
  perClass: number,
): { train: number[]; test: number[] } {
  const order = toFlat(s.permutation(y.length))
  const seen = new Map<number, number>()
  const train: number[] = []
  const test: number[] = []
  for (const i of order) {
    const k = seen.get(y[i]) ?? 0
    if (k < perClass) {
      train.push(i)
      seen.set(y[i], k + 1)
    } else test.push(i)
  }
  return { train, test }
}

/** Test accuracy of a lightly penalised logistic regression fitted on the training rows of a view. */
export function linearAccuracy(x: Value, y: readonly number[], split: { train: number[]; test: number[] }): number {
  // A penalty of 1e-3 on the summed log loss is alpha = 1e-3 / n on the engine's per-sample deviance.
  const model = linearModel({ family: 'binomial', alpha: 1e-3 / split.train.length }).fit({
    x: take(x, split.train, 0),
    y: split.train.map((i) => y[i]),
  })
  const p = toFlat(model.predict(take(x, split.test, 0)))
  return p.filter((q, j) => (q > 0.5 ? 1 : 0) === y[split.test[j]]).length / split.test.length
}

/** The settings of one graph: two blocks, an expected degree, an edge homophily and a feature signal. */
export type BlockSetting = { blockSize: number; degree: number; homophily: number; signal: number }

/** Draw the two-block contextual model of a setting, with two-dimensional features. */
export function drawBlockModel(key: Key, b: BlockSetting): BlockModel {
  const { pIn, pOut } = blockModelProbabilities({ classes: 2, ...b })
  const g = makeContextualSbm(key, {
    sizes: [b.blockSize, b.blockSize],
    pIn,
    pOut,
    order: 'blocks',
    features: 2,
    mu: b.signal,
    meanDirection: 'axis',
  }).data.graphs[0]
  if (!g?.nodeFeatures || !g.nodeLabels) throw new Error('drawBlockModel: the block model has no features or labels')
  return {
    graph: graph(toArray(g.edges) as [number, number][], { nodes: g.nNodes }),
    x: g.nodeFeatures,
    y: toFlat(g.nodeLabels),
  }
}

/** Test accuracy of every view on one drawn graph and one labelled split. */
export function viewAccuracies(d: BlockModel, split: { train: number[]; test: number[] }): Record<View, number> {
  const v = views(d)
  return Object.fromEntries(VIEWS.map((k) => [k, linearAccuracy(v[k], d.y, split)])) as Record<View, number>
}

/** The accuracy of each view against homophily, averaged over a few seeds. */
export function homophilySweep(options: {
  homophilies: readonly number[]
  setting: Omit<BlockSetting, 'homophily'>
  perClass: number
  seeds: number
}): Record<View, number[]> {
  const out = Object.fromEntries(VIEWS.map((k) => [k, [] as number[]])) as Record<View, number[]>
  for (const h of options.homophilies) {
    const total = Object.fromEntries(VIEWS.map((k) => [k, 0])) as Record<View, number>
    for (let seed = 0; seed < options.seeds; seed++) {
      const d = drawBlockModel(keyFromPath(0, 'heterophily', seed, 'graph', `h=${h}`), {
        ...options.setting,
        homophily: h,
      })
      const split = labelledSplit(new Generator(keyFromPath(0, 'heterophily', seed, 'split')), d.y, options.perClass)
      const acc = viewAccuracies(d, split)
      for (const k of VIEWS) total[k] += acc[k] / options.seeds
    }
    for (const k of VIEWS) out[k].push(total[k])
  }
  return out
}

/**
 * The accuracy each view would reach with every node of degree exactly $d$, Gaussian noise and the best linear rule:
 * $\Phi$ of the separation in noise units. Along the class-difference direction the two-dimensional features are a
 * scalar $\mu s_v + \varepsilon_v$ with $s_v = \pm 1$, $\mu$ the signal over $\sqrt 2$ and $\varepsilon_v$ standard
 * normal; the neighbour mean has mean $\mu (2h - 1) s_v$ and variance $1/d$. One value per homophily in
 * `homophilies`, as one vector call.
 */
export function idealAccuracies(
  view: View,
  homophilies: readonly number[],
  b: Omit<BlockSetting, 'blockSize' | 'homophily'>,
): number[] {
  const mu = b.signal / Math.SQRT2
  const d = b.degree
  const separations = homophilies.map((h) => {
    const r = 2 * h - 1
    return view === 'features'
      ? mu
      : view === 'gcn'
        ? (mu * Math.abs(1 + d * r)) / Math.sqrt(d + 1)
        : mu * Math.sqrt(1 + d * r * r)
  })
  return toFlat(ndtr(separations))
}
