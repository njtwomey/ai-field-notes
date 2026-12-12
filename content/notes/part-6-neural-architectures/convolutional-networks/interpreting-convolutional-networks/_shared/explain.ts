/**
 * Explanations of the chapter's small network, composed from omai-engine calls (OMAI_ENGINE_GAPS TR-1: the engine has
 * Grad-CAM and saliency; CAM, Grad-CAM++ weights, activation maximisation on raw pixels and the per-layer taps are site):
 * the activations of a layer, class activation maps from the classifier weights, Grad-CAM and Grad-CAM++ from the
 * gradient of a class score with respect to a layer, the input gradient, and activation maximisation by normalised
 * gradient ascent with an L2 penalty, jitter and blur.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { gradCam, interpolateMap, saliency } from 'omai-engine/explain'
import type { Sequential } from 'omai-engine/nn'
import { Generator, keyFromPath } from 'omai-engine/random'
import { gaussianFilter } from 'omai-engine/signal/image'
import { fromStorage, reshape, roll, sliceAxis, sum, toFlat, type Value } from 'omai-engine/tensor'
import { SIZE } from './small-cnn.ts'

/** The network's layers from `from` up to (not including) `to`, as one function of a value. */
export function layersBetween(net: Sequential, from: number, to: number): (x: Value) => Value {
  const layers = net.layers.slice(from, to)
  return (x) => layers.reduce((h, layer) => layer.forward(h) as Value, x)
}

/** Output c of a one-row output [1, k], as a scalar value (differentiable). */
export const classScore = (out: Value, c: number): Value => sum(sliceAxis(out, 1, c, c + 1))

/** A map divided by its largest absolute value, so it spans at most [−1, 1] (all zeros when the map is zero). */
export function normaliseMap(map: ArrayLike<number>): Float64Array {
  let m = 0
  for (let i = 0; i < map.length; i++) m = Math.max(m, Math.abs(map[i]))
  const out = Float64Array.from(map)
  if (m > 0) for (let i = 0; i < out.length; i++) out[i] /= m
  return out
}

/** Σ_k w_k A_k over the channels of maps [C, h, w] (flattened), optionally with negative cells set to 0. */
function weightedMapSum(maps: ArrayLike<number>, weights: ArrayLike<number>, cells: number, relu: boolean) {
  const out = new Float64Array(cells)
  for (let k = 0; k < weights.length; k++) for (let p = 0; p < cells; p++) out[p] += weights[k] * maps[k * cells + p]
  if (relu) for (let p = 0; p < cells; p++) out[p] = Math.max(0, out[p])
  return out
}

/** The class activation map M_c = Σ_k w_kc A_k (Zhou et al., 2016, eq. 1) of maps [C, h, w] (flattened). */
export function classActivationMap(maps: ArrayLike<number>, classWeights: ArrayLike<number>): Float64Array {
  return weightedMapSum(maps, classWeights, maps.length / classWeights.length, false)
}

/**
 * Grad-CAM (Selvaraju et al., 2017) or Grad-CAM++ (Chattopadhyay et al., 2018, eq. 19) of class c at the output of
 * `head`, with `tail` the rest of the network: the maps A and the gradient g = ∂y_c/∂A, channel weights the spatial
 * mean of g (Grad-CAM, by the engine's `gradCam`) or Σ a_ij max(0, g_ij) with a_ij = g² / (2g² + Σ_ab A_ab g³)
 * (Grad-CAM++), then ReLU(Σ_k α_k A_k), flattened [h · w].
 */
export function gradCamMap(
  head: (x: Value) => Value,
  tail: (a: Value) => Value,
  x: Value,
  c: number,
  weighting: 'grad-cam' | 'grad-cam++' = 'grad-cam',
): Float64Array {
  if (weighting === 'grad-cam') return Float64Array.from(gradCam(head, tail, x, { target: c })[0].flat())
  const a = head(x)
  const [, C = 1, h = 1, w = 1] = a.shape
  const cells = h * w
  const { grad } = valueAndGrad((v: Value) => classScore(tail(v), c))(a)
  const A = toFlat(a)
  const g = toFlat(grad as Value)
  const weights = new Float64Array(C)
  for (let k = 0; k < C; k++) {
    let sumA = 0
    for (let p = 0; p < cells; p++) sumA += A[k * cells + p]
    for (let p = 0; p < cells; p++) {
      const gi = g[k * cells + p]
      const denom = 2 * gi * gi + sumA * gi * gi * gi
      weights[k] += (denom !== 0 ? (gi * gi) / denom : 0) * Math.max(0, gi)
    }
  }
  return weightedMapSum(A, weights, cells, true)
}

/** A coarse h × w map (flattened) resampled bilinearly to SIZE × SIZE (flattened). */
export function upsample(coarse: ArrayLike<number>, h: number, w: number): Float64Array {
  const grid = Array.from({ length: h }, (_, i) => Array.from(coarse).slice(i * w, (i + 1) * w))
  return Float64Array.from(interpolateMap(grid, [SIZE, SIZE], 'bilinear').flat())
}

/** |∂y_c/∂x| of class c for one image (SIZE × SIZE values), by the engine's `saliency`. */
export function inputGradient(net: Sequential, image: ArrayLike<number>, c: number): Float64Array {
  const model = (v: Value) => net.forward(reshape(v, [-1, 1, SIZE, SIZE])) as Value
  const x = fromStorage(Float64Array.from(image), [1, SIZE * SIZE], 'float64')
  return Float64Array.from(toFlat(saliency(model, x, { target: c })))
}

/** Options of `activationMaximisation`. */
export type AscentOptions = {
  iterations: number
  stepSize: number
  /** Weight λ of the L2 penalty λ‖x‖². */
  l2: number
  /** Largest random shift (pixels) of the image before each gradient, undone on the gradient. */
  jitter: number
  /** σ (pixels) of a Gaussian blur every `blurEvery` steps; 0 for none. */
  blur: number
  blurEvery?: number
  /** Clip to this range after every step. */
  clip?: [number, number]
  /** Mean and standard deviation of the starting image. */
  init?: [number, number]
  seed: number
}

/**
 * Activation maximisation on raw pixels (Erhan et al., 2009; Olah et al., 2017): gradient ascent on f(x) − λ‖x‖² with
 * the gradient scaled to unit root-mean-square, the image shifted by a random jitter before each gradient, blurred every
 * few steps and clipped. Returns the image and f(x) at every step, the start included.
 */
export function activationMaximisation(f: (x: Value) => Value, options: AscentOptions) {
  const { iterations, stepSize, l2, blur, blurEvery = 4, clip, init = [0.5, 0.05] } = options
  const J = Math.max(0, Math.floor(options.jitter))
  const n = SIZE * SIZE
  const g = new Generator(keyFromPath(options.seed, 'ascent'))
  const clipped = (x: Float64Array) => {
    if (clip) for (let i = 0; i < n; i++) x[i] = Math.min(clip[1], Math.max(clip[0], x[i]))
    return x
  }
  const image = (x: Float64Array) => fromStorage(x, [SIZE, SIZE], 'float64')
  const valueOf = (x: Float64Array) => toFlat(f(image(x)))[0]
  const vg = valueAndGrad((v: Value) => f(v))
  let x = clipped(Float64Array.from(toFlat(g.normal([n], init[0], init[1]))))
  const images: number[][] = [Array.from(x)]
  const values: number[] = [valueOf(x)]
  for (let t = 1; t <= iterations; t++) {
    const [dr, dc] = J > 0 ? Array.from(g.integers(-J, J + 1, [2]).data) : [0, 0]
    const shifted = J > 0 ? roll(roll(image(x), dr, 0), dc, 1) : image(x)
    let grad = (vg(shifted).grad as Value) ?? shifted
    if (J > 0) grad = roll(roll(grad, -dr, 0), -dc, 1)
    const gr = toFlat(grad)
    const step = new Float64Array(n)
    let ss = 0
    for (let i = 0; i < n; i++) {
      step[i] = gr[i] - 2 * l2 * x[i]
      ss += step[i] * step[i]
    }
    const scale = stepSize / (Math.sqrt(ss / n) + 1e-12)
    let next = new Float64Array(n)
    for (let i = 0; i < n; i++) next[i] = x[i] + scale * step[i]
    if (blur > 0 && blurEvery > 0 && t % blurEvery === 0)
      next = Float64Array.from(toFlat(gaussianFilter(image(next), blur)))
    x = clipped(next)
    images.push(Array.from(x))
    values.push(valueOf(x))
  }
  return { images, values, index: images.map((_, t) => t) }
}
