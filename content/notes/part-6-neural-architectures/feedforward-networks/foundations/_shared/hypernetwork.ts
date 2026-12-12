/**
 * A hypernetwork for the foundations figures, composed from omai-engine calls: a multilayer perceptron (`mlp`) maps a
 * conditioning vector to the flat parameter vector of a small target perceptron, and the target is evaluated with those
 * generated weights, one weight set per row, by batched tensor operations. Stands in for a missing engine module (a
 * HyperNetwork in omai-engine/nn; see OMAI_ENGINE_GAPS.md, section foundations-1).
 */

import { mlp, type Module, type Params, Tanh } from 'omai-engine/nn'
import type { Key } from 'omai-engine/random'
import { add, mul, ravel, reshape, sliceAxis, sum, tanh, tensor, toFlat, type Value } from 'omai-engine/tensor'

/** Where each layer's weight matrix and bias sit in a target network's flat parameter vector. */
export type TargetLayout = {
  /** The target's widths, input first. */
  widths: number[]
  /** Per layer: the offset of its weight matrix (out × in, row by row) and of its bias (out). */
  layers: { inputs: number; outputs: number; weight: number; bias: number }[]
  /** The length of the flat vector. */
  count: number
}

/** The layout of the flat parameters of a perceptron with the given widths. */
export function targetLayout(widths: readonly number[]): TargetLayout {
  let offset = 0
  const layers = widths.slice(0, -1).map((inputs, l) => {
    const outputs = widths[l + 1]
    const weight = offset
    const bias = offset + inputs * outputs
    offset = bias + outputs
    return { inputs, outputs, weight, bias }
  })
  return { widths: [...widths], layers, count: offset }
}

/**
 * The target perceptron evaluated row by row with generated weights: row r of `x` goes through the network whose
 * parameters are row r of `weights`. Hidden layers use tanh; the output is affine.
 *
 * @param layout - The target's layout.
 * @param weights - Generated parameters, `[n, layout.count]`.
 * @param x - Inputs `[n, widths[0]]`.
 * @returns Outputs `[n, widths[last]]`.
 */
export function applyGenerated(layout: TargetLayout, weights: Value, x: Value): Value {
  const n = x.shape[0]
  let h: Value = x
  layout.layers.forEach((l, k) => {
    const W = reshape(sliceAxis(weights, 1, l.weight, l.bias), [n, l.outputs, l.inputs])
    const b = sliceAxis(weights, 1, l.bias, l.bias + l.outputs)
    const a = add(sum(mul(W, reshape(h, [n, 1, l.inputs])), 2), b)
    h = k < layout.layers.length - 1 ? tanh(a) : a
  })
  return h
}

/** The hypernetwork: a tanh perceptron from the conditioning vector to the target's flat parameters. */
export function hyperNetwork(conditioning: number, hidden: readonly number[], layout: TargetLayout, key: Key): Module {
  return mlp([conditioning, ...hidden, layout.count], { activation: () => new Tanh(), key })
}

/** A module's parameters as a flat array, to send from a worker. */
export const flatParams = (net: Module): number[] => Array.from(ravel(net.params).flat)

/** A module's parameter tree rebuilt from a flat array. */
export const paramsFrom = (net: Module, flat: readonly number[]): Params => ravel(net.params).unravel(flat)

/**
 * The weights a trained hypernetwork generates for one conditioning vector, and the target's outputs at the inputs.
 *
 * @param net - The hypernetwork (its structure).
 * @param params - Its trained parameters.
 * @param layout - The target's layout.
 * @param condition - One conditioning vector.
 * @param xs - Scalar inputs of a one-input target.
 * @returns The generated weights and the outputs.
 */
export function generated(
  net: Module,
  params: Params,
  layout: TargetLayout,
  condition: readonly number[],
  xs: readonly number[],
): { weights: number[]; ys: number[] } {
  const w = net.apply(params, tensor([[...condition]])) as Value
  const weights = toFlat(w)
  const rows = tensor(xs.map(() => weights))
  const ys = toFlat(applyGenerated(layout, rows, tensor(xs.map((v) => [v]))))
  return { weights, ys }
}
