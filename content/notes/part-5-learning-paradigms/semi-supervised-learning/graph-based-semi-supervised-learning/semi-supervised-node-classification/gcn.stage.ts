/**
 * The two-layer graph convolutional network of the few-label node figure (Kipf and Welling 2017): GCN layer, ReLU,
 * GCN layer, trained by full-batch Adam on the cross-entropy of the labelled nodes; run in the site's stage worker.
 */
import { crossEntropy } from 'omai-engine/losses'
import { fit, GCNConv, ModuleDict, type Params } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { relu, take, tensor, toArray } from 'omai-engine/tensor'
import { xy } from 'omai-engine/data'

/** The graph, node features and labelled nodes of one run. */
export interface GcnInput {
  /** Undirected edges as [from, to] pairs. */
  readonly edges: readonly (readonly [number, number])[]
  /** Node features, one row per node. */
  readonly x: number[][]
  /** The labelled nodes and their classes. */
  readonly train: readonly number[]
  readonly y: readonly number[]
  readonly hidden: number
  readonly steps: number
  readonly stepSize: number
  readonly seed: number
}

/** Trains the network and returns the logits of every node, [n, 2]. */
export function trainGcn(input: GcnInput, progress: (fraction: number) => void): number[][] {
  const d = input.x[0]?.length ?? 1
  const key = keyFromPath(0, input.seed, 'gcn')
  const net = new ModuleDict({
    conv1: new GCNConv(d, input.hidden, { key: keyFromPath(0, input.seed, 'gcn', 1) }),
    conv2: new GCNConv(input.hidden, 2, { key: keyFromPath(0, input.seed, 'gcn', 2) }),
  })
  // Both directions of every undirected edge, as PyTorch Geometric's edge index [2, 2E].
  const edgeIndex = tensor([input.edges.flatMap(([a, b]) => [a, b]), input.edges.flatMap(([a, b]) => [b, a])], {
    dtype: 'int32',
  })
  const x = tensor(input.x)
  const train = tensor([...input.train], { dtype: 'int32' })
  const targets = tensor(
    input.train.map((i) => input.y[i]),
    { dtype: 'int32' },
  )
  const conv1 = net.get('conv1')
  const conv2 = net.get('conv2')
  const logitsOf = (params: Params) => {
    const h = relu(conv1.apply(params['conv1'] as Params, { x, edgeIndex }))
    return conv2.apply(params['conv2'] as Params, { x: h, edgeIndex })
  }
  let done = 0
  fit(
    net,
    xy(
      input.train.map((i) => [i]),
      input.train.map((i) => input.y[i]),
    ),
    {
      objective: (params) => {
        done++
        if (done % 20 === 0) progress(Math.min(1, done / input.steps))
        return crossEntropy(take(logitsOf(params), train, 0), targets)
      },
      optimizer: adam({ learningRate: input.stepSize }),
      epochs: input.steps,
      key,
    },
  )
  return toArray(logitsOf(net.params)) as number[][]
}
