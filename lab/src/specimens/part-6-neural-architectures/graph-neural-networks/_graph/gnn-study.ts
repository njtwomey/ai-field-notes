/**
 * Semi-supervised node classification on Zachary's karate club (omai-engine's `karateClub`, one identity feature per
 * member) with a two-layer graph network composed from omai-engine/nn's functional layers: a GCN, GAT or GraphSAGE
 * layer with tanh, then a layer of the same kind to two logits (GAT: the first layer's heads concatenated, the second's
 * one head). Adam (omai-engine/optim) on the mean cross-entropy of the labelled members, with gradients from
 * omai-engine/autodiff. Runs in gnn.worker.ts; the page draws its checkpoints.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { karateClub } from 'omai-engine/datasets'
import { gatConv, gcnConv, messagePassing, sageConv, xavierUniform } from 'omai-engine/nn'
import { adam, applyUpdates } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import {
  add,
  eye,
  item,
  logSoftmax,
  matmul,
  mean,
  mul,
  neg,
  relu,
  sum,
  take,
  tanh,
  tensor,
  toArray,
  transpose,
  zeros,
  type Value,
} from 'omai-engine/tensor'

export type GnnKind = 'gcn' | 'gat' | 'sage'
export type SageAggregate = 'mean' | 'max' | 'pool' | 'sum'

export interface GnnInput {
  readonly kind: GnnKind
  /** Hidden units of the first layer (per head for GAT). */
  readonly hidden: number
  /** GAT: heads of the first layer. */
  readonly heads: number
  /** GraphSAGE: the aggregator of both layers (pool: the max of a ReLU layer over the neighbours). */
  readonly aggregate: SageAggregate
  /** The labelled members. */
  readonly train: readonly number[]
  readonly steps: number
  readonly stepSize: number
  readonly seed: number
}

export interface Checkpoint {
  readonly step: number
  /** Each member's two logits. */
  readonly logits: number[][]
  /** GAT: the first layer's attention on each message edge, averaged over heads. */
  readonly attention?: number[]
}

export interface GnnRun {
  readonly input: GnnInput
  readonly history: { step: number[]; loss: number[]; trainAccuracy: number[]; testAccuracy: number[] }
  readonly checkpoints: Checkpoint[]
  /** GAT: the message edges of the first layer (self loops included), source to target. */
  readonly edges?: { source: number[]; target: number[] }
  /** Whether the loss stopped being finite. */
  readonly diverged: boolean
}

/** The club: 34 members, 78 friendships as pairs, and the club each member joined (0 Mr. Hi, 1 Officer). */
export function karate(): { n: number; pairs: [number, number][]; labels: number[] } {
  const g = karateClub().graphs[0]
  if (!g?.nodeLabels) throw new Error('karateClub: no node labels')
  return {
    n: g.nNodes,
    pairs: (toArray(g.edges) as number[][]).map(([a, b]) => [a, b]),
    labels: (toArray(g.nodeLabels) as number[]).map(Number),
  }
}

type Params = Record<string, Value>
const CLASSES = 2

function initParams(input: GnnInput, features: number): Params {
  const { kind, hidden, heads, aggregate, seed } = input
  const w = (name: string, shape: number[]) => xavierUniform(keyFromPath(seed, 'gnn', name), shape)
  if (kind === 'gcn')
    return {
      w1: w('w1', [hidden, features]),
      b1: zeros([hidden]),
      w2: w('w2', [CLASSES, hidden]),
      b2: zeros([CLASSES]),
    }
  if (kind === 'gat') {
    const width = heads * hidden
    return {
      w1: w('w1', [width, features]),
      as1: w('as1', [heads, hidden]),
      ad1: w('ad1', [heads, hidden]),
      b1: zeros([width]),
      w2: w('w2', [CLASSES, width]),
      as2: w('as2', [1, CLASSES]),
      ad2: w('ad2', [1, CLASSES]),
      b2: zeros([CLASSES]),
    }
  }
  const p: Params = {
    wn1: w('wn1', [hidden, features]),
    bn1: zeros([hidden]),
    wr1: w('wr1', [hidden, features]),
    wn2: w('wn2', [CLASSES, hidden]),
    bn2: zeros([CLASSES]),
    wr2: w('wr2', [CLASSES, hidden]),
  }
  if (aggregate === 'pool')
    return {
      ...p,
      wp1: w('wp1', [features, features]),
      bp1: zeros([features]),
      wp2: w('wp2', [hidden, hidden]),
      bp2: zeros([hidden]),
    }
  return p
}

/** x W^T + b. */
const linear = (x: Value, w: Value, b?: Value) => (b ? add(matmul(x, transpose(w)), b) : matmul(x, transpose(w)))

/** A GraphSAGE layer; the pool aggregator takes the max over neighbours of ReLU(W_pool x_j + b_pool). */
function sage(x: Value, edgeIndex: number[][], p: Params, l: 1 | 2, aggregate: SageAggregate): Value {
  if (aggregate !== 'pool')
    return sageConv(
      x,
      edgeIndex,
      { weightNeighbour: p[`wn${l}`], biasNeighbour: p[`bn${l}`], weightRoot: p[`wr${l}`] },
      { aggregate },
    )
  const pooled = messagePassing(relu(linear(x, p[`wp${l}`], p[`bp${l}`])), edgeIndex, { aggregate: 'max' })
  return add(linear(pooled, p[`wn${l}`], p[`bn${l}`]), linear(x, p[`wr${l}`]))
}

/** The logits [N, 2], and for GAT the first layer's attention [E', heads] over its edge index. */
function forward(input: GnnInput, p: Params, x: Value, edgeIndex: number[][]) {
  const { kind, heads, aggregate } = input
  if (kind === 'gcn') {
    const h = tanh(gcnConv(x, edgeIndex, p.w1, { bias: p.b1 }))
    return { logits: gcnConv(h, edgeIndex, p.w2, { bias: p.b2 }) }
  }
  if (kind === 'gat') {
    const first = gatConv(x, edgeIndex, { weight: p.w1, attSrc: p.as1, attDst: p.ad1, bias: p.b1 }, { heads })
    const h = tanh(first.output)
    const second = gatConv(
      h,
      edgeIndex,
      { weight: p.w2, attSrc: p.as2, attDst: p.ad2, bias: p.b2 },
      { heads: 1, concat: false },
    )
    return { logits: second.output, first }
  }
  const h = tanh(sage(x, edgeIndex, p, 1, aggregate))
  return { logits: sage(h, edgeIndex, p, 2, aggregate) }
}

const argmax = (row: readonly number[]) => row.reduce((b, v, i) => (v > row[b] ? i : b), 0)

/**
 * Train on the labelled members by full-batch Adam, recording the loss and the labelled and unlabelled accuracy at
 * every step, and the logits (and GAT attention) at step 0, every max(1, round(steps/100)) steps and the end.
 */
export function gnnRun(input: GnnInput, progress?: (fraction: number) => void): GnnRun {
  const { n, pairs, labels } = karate()
  const x = eye(n)
  const edgeIndex = [
    [...pairs.map((e) => e[0]), ...pairs.map((e) => e[1])],
    [...pairs.map((e) => e[1]), ...pairs.map((e) => e[0])],
  ]
  const train = [...input.train]
  const isTrain = new Set(train)
  const targets = tensor(
    train.map((v) => Array.from({ length: CLASSES }, (_, c) => (c === labels[v] ? 1 / train.length : 0))),
  )
  const objective = valueAndGrad(
    (p: Params) => {
      const { logits } = forward(input, p, x, edgeIndex)
      return [neg(sum(mul(take(logSoftmax(logits, -1), train, 0), targets))), logits] as const
    },
    { hasAux: true },
  )
  const opt = adam({ learningRate: input.stepSize })
  let params = initParams(input, n)
  let state = opt.init(params)
  const every = Math.max(1, Math.round(input.steps / 100))
  const history = {
    step: [] as number[],
    loss: [] as number[],
    trainAccuracy: [] as number[],
    testAccuracy: [] as number[],
  }
  const checkpoints: Checkpoint[] = []
  let edges: GnnRun['edges']
  let diverged = false
  for (let t = 0; t <= input.steps; t++) {
    const { value, grad, aux } = objective(params)
    const loss = item(value)
    const logits = toArray(aux as Value) as number[][]
    let a = 0
    let b = 0
    logits.forEach((row, v) => {
      const ok = argmax(row) === labels[v] ? 1 : 0
      if (isTrain.has(v)) a += ok
      else b += ok
    })
    history.step.push(t)
    history.loss.push(loss)
    history.trainAccuracy.push(a / Math.max(1, isTrain.size))
    history.testAccuracy.push(b / Math.max(1, n - isTrain.size))
    diverged = !Number.isFinite(loss)
    if (t % every === 0 || t === input.steps || diverged) {
      let attention: number[] | undefined
      if (input.kind === 'gat') {
        const { first } = forward(input, params, x, edgeIndex)
        if (first) {
          attention = (toArray(mean(first.attention, 1)) as number[]).map(Number)
          if (!edges) {
            const ei = toArray(first.edgeIndex) as number[][]
            edges = { source: ei[0].map(Number), target: ei[1].map(Number) }
          }
        }
      }
      checkpoints.push({ step: t, logits, ...(attention ? { attention } : {}) })
    }
    if (diverged || t === input.steps) break
    const step = opt.update(grad, state, params)
    state = step.state
    params = applyUpdates(params, step.updates) as Params
    if (t % 10 === 0) progress?.(t / input.steps)
  }
  return { input, history, checkpoints, ...(edges ? { edges } : {}), diverged }
}
