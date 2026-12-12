/**
 * The velocity network of the flow-matching figures and the data it is trained on, composed from omai-engine: a small
 * MLP (`mlp` with SiLU) over a 2-D point and the features [t, sin 2πt, cos 2πt] of the time t ∈ [0, 1], its parameters
 * packed as plain arrays for the trip from the stage worker to the page, and Euler integration of the learned ODE
 * dx/dt = v(x, t) with `odeint`. Time runs from noise (t = 0) to data (t = 1).
 */
import { generate } from 'omai-engine/data'
import { gaussianRing, moons } from 'omai-engine/datasets'
import { euler, odeint } from 'omai-engine/dynamics/ode'
import { mlp, type Params, SiLU } from 'omai-engine/nn'
import { keyFromPath } from 'omai-engine/random'
import {
  concat,
  cos,
  full,
  mul,
  reshape,
  sin,
  sub,
  tensor,
  type Tensor,
  toArray,
  toFlat,
  treeFlatten,
  treeUnflatten,
  type Value,
} from 'omai-engine/tensor'

/** The 2-D training sets. */
export type FlowDataset = 'moons' | 'ring'

export const DATASETS: { value: FlowDataset; label: string }[] = [
  { value: 'moons', label: 'Two moons' },
  { value: 'ring', label: '8-Gaussian ring' },
]

/** Hidden widths of the velocity network. */
export const HIDDEN = [32, 32] as const

/** The number of training points. */
export const DATA_SIZE = 512

/**
 * The training data `[512, 2]`: two moons (noise 0.06), centred and scaled by 1.6 so that the spread is about 1, or
 * eight Gaussian modes of standard deviation 0.15 on a circle of radius 2.
 *
 * @param name - The dataset.
 * @returns The points as rows.
 */
export function flowData(name: FlowDataset): number[][] {
  const key = keyFromPath(0, 7, name === 'moons' ? 1 : 2)
  if (name === 'moons') {
    const x = generate(moons, { knobs: { n: DATA_SIZE, noise: 0.06 }, key }).data.x as Tensor
    return toArray(mul(sub(x, tensor([[0.5, 0.25]])), 1.6)) as number[][]
  }
  const x = generate(gaussianRing, { knobs: { n: DATA_SIZE, modes: 8, radius: 2, sd: 0.15 }, key }).data.x as Tensor
  return toArray(x) as number[][]
}

/** The time features [t, sin 2πt, cos 2πt] of a column of times `[B, 1]`. */
export function timeFeatures(t: Value): Value {
  return concat([t, sin(mul(t, 2 * Math.PI)), cos(mul(t, 2 * Math.PI))], 1)
}

/** A fresh velocity network: 2 + 3 inputs, two hidden SiLU layers, 2 outputs. */
export function velocityNetwork(seed = 0) {
  return mlp([5, ...HIDDEN, 2], { activation: () => new SiLU(), key: keyFromPath(seed, 8) })
}

/** Network parameters as plain arrays: one entry per leaf, in the order of `treeFlatten`. */
export type PackedParams = { readonly data: number[]; readonly shape: number[] }[]

/** Pack a parameter tree for postMessage. */
export function packParams(params: Params): PackedParams {
  return treeFlatten(params).leaves.map((leaf) => ({ data: Array.from(toFlat(leaf)), shape: [...leaf.shape] }))
}

/**
 * Rebuild a parameter tree from its packed form.
 *
 * @param packed - The leaves, as `packParams` gave them.
 * @param template - Parameters of a network of the same shape (default: a fresh velocity network).
 * @returns The tree.
 */
export function unpackParams(packed: PackedParams, template: Params = velocityNetwork().params): Params {
  const { def } = treeFlatten(template)
  return treeUnflatten(
    def,
    packed.map((leaf) => reshape(tensor(leaf.data), leaf.shape)),
  ) as Params
}

/** The learned velocity v(x, t) for a batch `[B, 2]` at one time. */
export function velocityOf(params: Params): (t: number, x: Value) => Value {
  const net = velocityNetwork()
  return (t, x) => net.apply(params, concat([x, timeFeatures(full([x.shape[0] ?? 1, 1], t))], 1))
}

/**
 * Integrate dx/dt = v(x, t) from t = 0 to t = 1 with `steps` Euler steps.
 *
 * @param v - The velocity field.
 * @param start - Starting points `[B, 2]` (noise).
 * @param steps - The number of Euler steps.
 * @returns The states at t = 0, 1/steps, …, 1, as `[steps + 1][B][2]`.
 */
export function eulerPaths(v: (t: number, x: Value) => Value, start: number[][], steps: number): number[][][] {
  if (start.length === 0) return Array.from({ length: steps + 1 }, () => [])
  const times = Array.from({ length: steps + 1 }, (_, i) => i / steps)
  return toArray(odeint(v, tensor(start), times, { method: euler({ dt: 1 / steps }) })) as number[][][]
}

/** The rows of one coordinate of a set of paths, as curves: path b is `paths[k][b]` over k. */
export function pathCurves(paths: number[][][]): { x: number[]; y: number[] }[] {
  const count = paths[0]?.length ?? 0
  return Array.from({ length: count }, (_, b) => ({
    x: paths.map((step) => step[b]?.[0] ?? 0),
    y: paths.map((step) => step[b]?.[1] ?? 0),
  }))
}
