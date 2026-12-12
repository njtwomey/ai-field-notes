/**
 * Figure-specific compositions for the recurrent-network notes, built from omai-engine calls: a random recurrent
 * matrix rescaled to a chosen spectral radius, an unrolled Elman network, the size of the backpropagated signal from
 * every loss step to every earlier state (a stand-in for a missing engine `gradientByLag`), the window a truncated
 * backward pass reaches, and the input sensitivities of stacked and bidirectional networks.
 */
import { jacrev } from 'omai-engine/autodiff'
import { GRU, LSTM, recurrent, RNN, rnnCell } from 'omai-engine/nn'
import { eigvals } from 'omai-engine/numerics/linalg'
import { Generator, keyFromPath } from 'omai-engine/random'
import { matmul, mul, reshape, sliceAxis, tensor, toFlat, type Value } from 'omai-engine/tensor'

/** A seeded standard-normal sequence of `T` scalar inputs, as rows [T][1]. */
export function randomSequence(T: number, seed: number): number[][] {
  return toFlat(new Generator(keyFromPath(seed, T)).normal([T])).map((v) => [v])
}

/** A seeded random unit vector of length `n` (a fixed readout direction). */
export function unitVector(n: number, seed: number): number[] {
  const v = toFlat(new Generator(keyFromPath(seed, n, 1)).normal([n]))
  const size = Math.hypot(...v)
  return v.map((a) => a / size)
}

/** The largest modulus of the eigenvalues of a square matrix. */
export function spectralRadius(w: Value): number {
  const { re, im } = eigvals(w)
  const imag = toFlat(im)
  return Math.max(...toFlat(re).map((a, i) => Math.hypot(a, imag[i] ?? 0)))
}

/** An Elman network's weights: recurrent `w` [n, n] at spectral radius `rho`, input `u` [n, m]. */
export interface ElmanWeights {
  readonly w: Value
  readonly u: Value
  readonly n: number
  readonly m: number
}

/** A Gaussian recurrent matrix rescaled to spectral radius `rho`, and Gaussian input weights; seeded. */
export function elmanWeights(n: number, m: number, rho: number, seed: number): ElmanWeights {
  const r = new Generator(keyFromPath(seed, n, m))
  const g = r.normal([n, n])
  const u = r.normal([n, m])
  return { w: mul(rho / spectralRadius(g), g), u, n, m }
}

/** The weights with the recurrent matrix rescaled to another spectral radius (the shape of `w` is kept). */
export function rescale(weights: ElmanWeights, rho: number): ElmanWeights {
  return { ...weights, w: mul(rho / spectralRadius(weights.w), weights.w) }
}

/** The hidden states h_1 … h_T ([T][n]) of a tanh Elman network from h_0 = 0, by the engine's `recurrent`. */
export function unrollElman(weights: ElmanWeights, inputs: readonly (readonly number[])[]): number[][] {
  const T = inputs.length
  const x = reshape(tensor(inputs.map((row) => [...row])), [T, 1, weights.m])
  const { output } = recurrent(x, [[{ weightIh: weights.u, weightHh: weights.w }]], { mode: 'RNN_TANH' })
  const flat = toFlat(output)
  return Array.from({ length: T }, (_, t) => flat.slice(t * weights.n, (t + 1) * weights.n))
}

/**
 * The one-step Jacobians J_t = ∂h_t/∂h_{t−1} along a trajectory, each [n, n], from the engine's reverse-mode
 * `jacrev` of one `rnnCell` step (so they hold for the cell, not for a formula copied beside it).
 */
export function stepJacobians(
  weights: ElmanWeights,
  inputs: readonly (readonly number[])[],
  states: readonly (readonly number[])[],
): Value[] {
  const { n } = weights
  const params = { weightIh: weights.u, weightHh: weights.w }
  return inputs.map((x, t) => {
    const prev = t === 0 ? new Array<number>(n).fill(0) : [...states[t - 1]]
    const xt = tensor([[...x]])
    const step = (h: Value) => reshape(rnnCell(xt, reshape(h, [1, n]), params), [n])
    return jacrev(step)(tensor(prev))
  })
}

/**
 * The size of the backpropagated signal from each loss to each earlier state (stands in for a missing engine
 * `gradientByLag`). With the loss at step t read through a fixed unit readout r, L_t = r·h_t, entry [t][k] is
 * ‖∂L_t/∂h_k‖ = ‖rᵀ J_t J_{t−1} ⋯ J_{k+1}‖ for k ≤ t (0-based steps) and NaN for k > t.
 */
export function adjointNorms(jacobians: readonly Value[], readout: readonly number[]): number[][] {
  const T = jacobians.length
  const out: number[][] = []
  for (let t = 0; t < T; t++) {
    const row = new Array<number>(T).fill(Number.NaN)
    let v: Value = tensor([[...readout]])
    row[t] = Math.hypot(...readout)
    for (let k = t - 1; k >= 0; k--) {
      v = matmul(v, jacobians[k + 1])
      row[k] = Math.hypot(...toFlat(v))
    }
    out.push(row)
  }
  return out
}

/**
 * The earliest state (1-based) that the loss at step t (1-based) backpropagates to under truncated BPTT(k1, k2) over
 * T steps: every k1 steps (and at step T) the losses since the last update are backpropagated through the last k2
 * states. Returns t + 1 when the loss falls outside its update's window (k2 < k1), so it sends no gradient at all.
 */
export function truncationStart(t: number, T: number, k1: number, k2: number): number {
  const update = Math.min(T, Math.ceil(t / k1) * k1)
  const start = Math.max(1, update - k2 + 1)
  return t >= start ? start : t + 1
}

/** Mean backpropagated signal per lag under full and truncated BPTT, and the share of each lag's terms kept. */
export interface LagProfile {
  /** Mean over loss steps t of ‖∂L_t/∂h_{t−ℓ}‖, for ℓ = 0 … T − 1. */
  readonly full: number[]
  /** The same mean with the terms truncated BPTT(k1, k2) drops counted as zero. */
  readonly truncated: number[]
  /** The share of the loss steps whose lag-ℓ term truncated BPTT keeps. */
  readonly kept: number[]
}

/** The lag profile of an `adjointNorms` table under truncated BPTT(k1, k2). */
export function lagProfile(norms: readonly (readonly number[])[], k1: number, k2: number): LagProfile {
  const T = norms.length
  const full: number[] = []
  const truncated: number[] = []
  const kept: number[] = []
  for (let lag = 0; lag < T; lag++) {
    let all = 0
    let cut = 0
    let count = 0
    let keep = 0
    for (let t = lag; t < T; t++) {
      const v = norms[t]?.[t - lag] ?? 0
      all += v
      count++
      if (t - lag + 1 >= truncationStart(t + 1, T, k1, k2)) {
        cut += v
        keep++
      }
    }
    full.push(all / count)
    truncated.push(cut / count)
    kept.push(keep / count)
  }
  return { full, truncated, kept }
}

/** A node of an unrolled stacked network: an input, a state of one direction of one layer, or an output. */
export interface UnrolledNode {
  readonly id: string
  readonly kind: 'input' | 'forward' | 'backward' | 'output'
  /** Time step, 1-based. */
  readonly t: number
  /** Layer, 1-based (0 for inputs, layers + 1 for outputs). */
  readonly layer: number
  /** Drawing position: x is the step, y the row. */
  readonly x: number
  readonly y: number
}

/** The unrolled graph of a stacked, optionally bidirectional recurrent network over T steps. */
export interface UnrolledGraph {
  readonly nodes: UnrolledNode[]
  readonly edges: { readonly from: string; readonly to: string }[]
  /** The ids of the nodes output s (1-based) depends on, itself included. */
  readonly ancestors: (s: number) => Set<string>
  /** The height of the drawing (rows 0 … top). */
  readonly top: number
}

/**
 * The unrolled graph: inputs on row 0, then per layer a forward row (and a backward row when bidirectional), outputs on
 * the top row. Edges run along time within a direction (left to right forward, right to left backward), from both
 * directions of a layer at step t to both directions of the next layer at step t, and from the top layer to the output.
 */
export function unrolledGraph(T: number, layers: number, bidirectional: boolean): UnrolledGraph {
  const nodes: UnrolledNode[] = []
  const edges: { from: string; to: string }[] = []
  const rowsPerLayer = bidirectional ? 2 : 1
  const top = layers * rowsPerLayer + 1
  const id = (kind: UnrolledNode['kind'], layer: number, t: number) => `${kind}:${layer}:${t}`
  const dirs: ('forward' | 'backward')[] = bidirectional ? ['forward', 'backward'] : ['forward']
  for (let t = 1; t <= T; t++) {
    nodes.push({ id: id('input', 0, t), kind: 'input', t, layer: 0, x: t, y: 0 })
    nodes.push({ id: id('output', layers + 1, t), kind: 'output', t, layer: layers + 1, x: t, y: top })
    for (let l = 1; l <= layers; l++)
      dirs.forEach((d, j) =>
        nodes.push({ id: id(d, l, t), kind: d, t, layer: l, x: t, y: (l - 1) * rowsPerLayer + 1 + j }),
      )
  }
  for (let l = 1; l <= layers; l++)
    for (const d of dirs)
      for (let t = 1; t <= T; t++) {
        const below = l === 1 ? [id('input', 0, t)] : dirs.map((e) => id(e, l - 1, t))
        for (const from of below) edges.push({ from, to: id(d, l, t) })
        if (d === 'forward' && t > 1) edges.push({ from: id(d, l, t - 1), to: id(d, l, t) })
        if (d === 'backward' && t < T) edges.push({ from: id(d, l, t + 1), to: id(d, l, t) })
      }
  for (let t = 1; t <= T; t++)
    for (const d of dirs) edges.push({ from: id(d, layers, t), to: id('output', layers + 1, t) })

  const parents = new Map<string, string[]>()
  for (const e of edges) parents.set(e.to, [...(parents.get(e.to) ?? []), e.from])
  const ancestors = (s: number) => {
    const seen = new Set<string>()
    const stack = [id('output', layers + 1, s)]
    while (stack.length) {
      const n = stack.pop() as string
      if (seen.has(n)) continue
      seen.add(n)
      stack.push(...(parents.get(n) ?? []))
    }
    return seen
  }
  return { nodes, edges, ancestors, top }
}

/** The recurrent cell kinds of the stacked and bidirectional figure. */
export type CellKind = 'RNN' | 'LSTM' | 'GRU'

/** The engine module of a stacked, optionally bidirectional network with scalar inputs. */
function makeNet(cell: CellKind, layers: number, bidirectional: boolean, hidden: number, inputSize = 1) {
  const options = { numLayers: layers, bidirectional }
  return cell === 'LSTM'
    ? new LSTM(inputSize, hidden, options)
    : cell === 'GRU'
      ? new GRU(inputSize, hidden, options)
      : new RNN(inputSize, hidden, options)
}

/** The parameter count of a stacked, optionally bidirectional network (the engine module's own count). */
export function recurrentParameterCount(
  cell: CellKind,
  layers: number,
  bidirectional: boolean,
  hidden: number,
  inputSize: number,
): number {
  return makeNet(cell, layers, bidirectional, hidden, inputSize).parameterCount()
}

/**
 * For a stacked, optionally bidirectional network of `layers` layers with `hidden` units per direction, the norm of
 * ∂y_s/∂x_t for every input step t, where y_s is the top layer's output at step s (0-based) on a scalar input
 * sequence. Weights come from the engine module's PyTorch initialisation with a fixed key; the Jacobian from `jacrev`.
 */
export function inputSensitivity(
  cell: CellKind,
  layers: number,
  bidirectional: boolean,
  hidden: number,
  inputs: readonly number[],
  s: number,
): number[] {
  const T = inputs.length
  const net = makeNet(cell, layers, bidirectional, hidden)
  const params = net.initParams(keyFromPath(11, layers, bidirectional ? 1 : 0, ['RNN', 'LSTM', 'GRU'].indexOf(cell)))
  const width = (bidirectional ? 2 : 1) * hidden
  const f = (x: Value) => {
    const out = net.apply(params, reshape(x, [T, 1, 1])).output as Value
    return reshape(sliceAxis(out, 0, s, s + 1), [width])
  }
  const J = toFlat(jacrev(f)(tensor([...inputs])))
  return Array.from({ length: T }, (_, t) => Math.hypot(...Array.from({ length: width }, (_, i) => J[i * T + t] ?? 0)))
}
