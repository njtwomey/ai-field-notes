import { functional, mlp, xavierUniform, zerosInit, type Module, type Params } from 'omai-engine/nn'
import { split, type Key } from 'omai-engine/random'
import type { Tensor, Value } from 'omai-engine/tensor'

/** A network in functional form: its starting parameters and its output for any parameters. */
export type Network = { params: Params; apply: (params: Params, x: Value) => Value }

/**
 * omai's multilayer perceptron with Glorot-uniform weights and zero biases in place of PyTorch's default start (the
 * start aifn's `Mlp` with `xavierUniform()` gave), the usual choice for tanh-like units.
 *
 * @param widths The layer widths, input first.
 * @param activation Builds the hidden activation.
 * @param key The key of the weights.
 * @returns The starting parameters and the forward pass.
 */
export function xavierMlp(widths: readonly number[], activation: () => Module, key: Key): Network {
  const net = functional(mlp(widths, { activation }))
  const layers = Object.entries(net.init(key))
  const keys = split(key, layers.length)
  const params: Params = Object.fromEntries(
    layers.map(([name, layer], i) => {
      const { weight } = layer as { weight: Tensor }
      return [name, { weight: xavierUniform(keys[i], weight.shape), bias: zerosInit([weight.shape[0]]) }]
    }),
  )
  return { params, apply: (p, x) => net.apply(p, x) }
}
