/**
 * A deep fully connected network at initialisation, for the signal-propagation figures in the training notes, composed
 * from engine calls. Layer l has a [n, n] weight W_l drawn by an engine initialiser (`normalInit` with standard
 * deviation 0.01, `xavierNormal` or `kaimingNormal` for ReLU) from the key (seed, l), so the three schemes draw
 * scaled copies of the same matrices and their curves differ only by the setting. A plain layer outputs
 * h_l = φ(W_l h_{l-1}). A residual layer uses the pre-activation form h_l = h_{l-1} + α W_l φ(h_{l-1}), whose branch
 * output has mean zero. The activations are the engine's (`activation`); the backward pass starts from a standard-normal
 * gradient at the top and applies each layer's pullback (`vjp`) down to the input. No biases.
 */
import { vjp } from 'omai-engine/autodiff'
import { activation as activationFunction, kaimingNormal, normalInit, xavierNormal } from 'omai-engine/nn'
import { keyFromPath } from 'omai-engine/random'
import { add, item, matmul, mean, mul, square, transpose, type Tensor, type Value } from 'omai-engine/tensor'

export const WIDTH = 128
export const BATCH = 32
export const MAX_DEPTH = 50

export type Activation = 'linear' | 'tanh' | 'sigmoid' | 'relu'
export type InitScheme = 'small' | 'xavier' | 'he'

const PHI: Record<Activation, (x: Value) => Value> = {
  linear: activationFunction('identity'),
  tanh: activationFunction('tanh'),
  sigmoid: activationFunction('sigmoid'),
  relu: activationFunction('relu'),
}

export const INIT_LABEL: Record<InitScheme, string> = {
  small: '$\\mathcal{N}(0, 0.01^2)$',
  xavier: 'Xavier ($1/n$)',
  he: 'He ($2/n$)',
}

/** One layer's weights under a scheme. Fan-in equals fan-out here, so Xavier's 2/(n_in + n_out) is 1/n. */
function drawWeight(scheme: InitScheme, seed: number, layer: number): Tensor {
  const key = keyFromPath(0, seed, layer)
  const shape = [WIDTH, WIDTH]
  switch (scheme) {
    case 'small':
      return normalInit(key, shape, 0, 0.01)
    case 'xavier':
      return xavierNormal(key, shape)
    case 'he':
      return kaimingNormal(key, shape, { nonlinearity: 'relu' })
  }
}

/** The input batch and the top gradient, both [BATCH, WIDTH] standard normal, and the weights drawn so far. */
export type Draws = {
  seed: number
  input: Tensor
  topGrad: Tensor
  weights: Map<InitScheme, Tensor[]>
}

export function draws(seed: number): Draws {
  return {
    seed,
    input: normalInit(keyFromPath(0, seed, 1000), [BATCH, WIDTH]),
    topGrad: normalInit(keyFromPath(0, seed, 1001), [BATCH, WIDTH]),
    weights: new Map(),
  }
}

/** The first `depth` weight matrices of a scheme, drawn on first use and kept with the draws. */
function weightsOf(d: Draws, scheme: InitScheme, depth: number): Tensor[] {
  const have = d.weights.get(scheme) ?? []
  for (let l = have.length; l < depth; l++) have.push(drawWeight(scheme, d.seed, l))
  d.weights.set(scheme, have)
  return have
}

const rms = (v: Value) => Math.max(Math.sqrt(item(mean(square(v)))), 1e-300)

export type Profile = {
  /** RMS of h_l over units and batch, for l = 0 (the input) to depth. */
  activation: number[]
  /** RMS of ∂ℓ/∂h_l, for l = 0 to depth. */
  gradient: number[]
}

export function propagate(
  d: Draws,
  { activation, init, depth, alpha = 0 }: { activation: Activation; init: InitScheme; depth: number; alpha?: number },
): Profile {
  const phi = PHI[activation]
  const weights = weightsOf(d, init, depth)
  const pullbacks: ((g: Value) => Value)[] = []
  let h: Value = d.input
  const hs = [rms(h)]
  for (let l = 0; l < depth; l++) {
    const wT = transpose(weights[l] as Tensor)
    // Rows of h are examples, so W h becomes h Wᵀ.
    const layer = alpha > 0 ? (x: Value) => add(x, mul(alpha, matmul(phi(x), wT))) : (x: Value) => phi(matmul(x, wT))
    const step: { out: Value; pullback: (g: Value) => Value } = vjp(layer, h)
    pullbacks.push(step.pullback)
    h = step.out
    hs.push(rms(h))
  }
  let g: Value = d.topGrad
  const gs = [rms(g)]
  for (let l = depth - 1; l >= 0; l--) {
    g = (pullbacks[l] as (g: Value) => Value)(g)
    gs.push(rms(g))
  }
  return { activation: hs, gradient: gs.reverse() }
}
