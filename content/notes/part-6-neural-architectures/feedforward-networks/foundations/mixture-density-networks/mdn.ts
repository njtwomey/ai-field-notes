/**
 * The mixture density network figure's pieces, composed from omai-engine calls: Bishop's (1994) inverse problem as a
 * seeded sample, the two networks (an MDN with a K-component Gaussian head and the squared-error network of the same
 * body), the head read as mixture weights, means and scales, and predictions from a flat parameter vector.
 */

import { standardScaler } from 'omai-engine/learn/preprocessing'
import { mixtureDensityNll } from 'omai-engine/losses'
import { mlp, type Module, Tanh, xavierUniform } from 'omai-engine/nn'
import { foldIn, Generator, type Key, keyFromPath } from 'omai-engine/random'
import {
  add,
  exp,
  neg,
  ravel,
  sliceAxis,
  softmax,
  tensor,
  toArray,
  toFlat,
  treeMap,
  type Value,
  zeros,
} from 'omai-engine/tensor'

/** The floor added to every component standard deviation, σ = floor + exp(s). */
export const SCALE_FLOOR = 1e-3

/** The forward map x = t + 0.3 sin(2πt), whose inverse has three branches in the middle. */
export const forward = (t: number): number => t + 0.3 * Math.sin(2 * Math.PI * t)

/** Bishop's inverse problem: t ~ U(0, 1), x = t + 0.3 sin(2πt) + ε with ε ~ N(0, noise²); predict t from x. */
export function bishopData(noise: number, n = 350): { x: number[]; t: number[] } {
  const g = new Generator(keyFromPath(0, 'bishop', Math.round(noise * 1000)))
  const t = toFlat(g.uniform([n]))
  const e = toFlat(g.normal([n]))
  return { x: t.map((v, i) => forward(v) + noise * e[i]), t }
}

/** The mean and the population standard deviation of the inputs (the engine's standard scaler): the network sees (x − shift) / scale. */
export function standardisation(x: readonly number[]): { shift: number; scale: number } {
  const { mean, scale } = standardScaler().fit({ x: x.map((v) => [v]) }).params
  return { shift: mean[0], scale: scale[0] }
}

/** The MDN's body with a K(1 + 2) head (weights logits, means, scales), or the squared-error network's single output. */
export function network(kind: 'mixture' | 'mean', components: number, width: number): Module {
  return mlp([1, width, kind === 'mixture' ? 3 * components : 1], { activation: () => new Tanh() })
}

/** Xavier-uniform weights and zero biases for a network, drawn from `key`. */
export function xavierParams(net: Module, key: Key): Module {
  let i = 0
  const params = treeMap((leaf: Value) => {
    const shape = [...leaf.shape]
    i++
    return shape.length === 2 ? xavierUniform(foldIn(key, i), shape) : zeros(shape)
  }, net.initParams(key))
  return net.setParams(params)
}

/** The MDN head [n, 3K] as logits, means and scales σ = floor + exp(s). */
export function mixtureHead(out: Value, components: number): { logits: Value; means: Value; scales: Value } {
  const K = components
  return {
    logits: sliceAxis(out, 1, 0, K),
    means: sliceAxis(out, 1, K, 2 * K),
    scales: add(exp(sliceAxis(out, 1, 2 * K, 3 * K)), SCALE_FLOOR),
  }
}

/** The mixture's NLL averaged over rows. */
export function mixtureNll(out: Value, y: Value, components: number): Value {
  const h = mixtureHead(out, components)
  return mixtureDensityNll(h.logits, h.means, h.scales, y)
}

/** A network's output on raw inputs, from a flat parameter vector (as the run records it). */
function outputOf(net: Module, flat: readonly number[], xs: readonly number[], std: { shift: number; scale: number }) {
  const { unravel } = ravel(net.initParams(keyFromPath(0, 'template')))
  const x = tensor(xs.map((v) => [(v - std.shift) / std.scale]))
  return net.apply(unravel(flat), x)
}

/** The mixture at each input: weights, means and scales, [n][K] each. */
export function mixtureAt(
  net: Module,
  flat: readonly number[],
  xs: readonly number[],
  std: { shift: number; scale: number },
  components: number,
): { weights: number[][]; means: number[][]; scales: number[][] } {
  const h = mixtureHead(outputOf(net, flat, xs, std), components)
  return {
    weights: toArray(softmax(h.logits, 1)) as number[][],
    means: toArray(h.means) as number[][],
    scales: toArray(h.scales) as number[][],
  }
}

/** The squared-error network's prediction E[t | x] at each input. */
export function meanAt(
  net: Module,
  flat: readonly number[],
  xs: readonly number[],
  std: { shift: number; scale: number },
) {
  return toFlat(outputOf(net, flat, xs, std))
}

/**
 * The conditional density p(t | x) of one mixture row at the points ts, by the mixture NLL of each point (one call over
 * all points, rows repeated).
 */
export function densityAt(
  weights: readonly number[],
  means: readonly number[],
  scales: readonly number[],
  ts: readonly number[],
): number[] {
  const logits = ts.map(() => weights.map((w) => Math.log(Math.max(w, 1e-300))))
  const mu = ts.map(() => [...means])
  const sd = ts.map(() => [...scales])
  return toFlat(neg(mixtureDensityNll(logits, mu, sd, [...ts], { reduction: 'none' }))).map(Math.exp)
}

/**
 * p(t | x) on a grid: rows are the points ts, columns the mixture rows (one input each), each column divided by its
 * largest value so every input's density peaks at 1. One NLL call over every (input, point) pair.
 */
export function normalisedDensityGrid(
  mix: { weights: number[][]; means: number[][]; scales: number[][] },
  ts: readonly number[],
): number[][] {
  const G = mix.weights.length
  const logits: number[][] = []
  const mu: number[][] = []
  const sd: number[][] = []
  const y: number[] = []
  for (let j = 0; j < G; j++) {
    const lw = mix.weights[j].map((w) => Math.log(Math.max(w, 1e-300)))
    for (const t of ts) {
      logits.push(lw)
      mu.push(mix.means[j])
      sd.push(mix.scales[j])
      y.push(t)
    }
  }
  const p = toFlat(neg(mixtureDensityNll(logits, mu, sd, y, { reduction: 'none' }))).map(Math.exp)
  const z = ts.map(() => new Array<number>(G).fill(0))
  for (let j = 0; j < G; j++) {
    let top = 0
    for (let i = 0; i < ts.length; i++) top = Math.max(top, p[j * ts.length + i])
    for (let i = 0; i < ts.length; i++) z[i][j] = p[j * ts.length + i] / (top || 1)
  }
  return z
}

/** Eight targets observed at one input, in two clusters of four: the data of the variance-collapse figure. */
export const COLLAPSE_TARGETS = [0.15, 0.2, 0.24, 0.3, 0.68, 0.74, 0.79, 0.83]

/**
 * The average mixture NLL of the targets as the first component's standard deviation runs over `sigmas`, with σ₁ =
 * floor + sigma and the other parameters fixed. One engine NLL call over every (sigma, target) pair.
 *
 * @param targets - The targets, all at one input.
 * @param weights - The mixture weights (positive, summing to 1).
 * @param means - The component means.
 * @param scales - The component standard deviations; the first is replaced by floor + sigma.
 * @param sigmas - The values of the first component's standard deviation.
 * @param floor - The floor added to it (0 for none).
 * @returns The average NLL at each sigma.
 */
export function nllAgainstScale(
  targets: readonly number[],
  weights: readonly number[],
  means: readonly number[],
  scales: readonly number[],
  sigmas: readonly number[],
  floor: number,
): number[] {
  const logits = weights.map((w) => Math.log(w))
  const rows = { logits: [] as number[][], means: [] as number[][], scales: [] as number[][], y: [] as number[] }
  for (const s of sigmas) {
    for (const t of targets) {
      rows.logits.push(logits)
      rows.means.push([...means])
      rows.scales.push([floor + s, ...scales.slice(1)])
      rows.y.push(t)
    }
  }
  const terms = toFlat(mixtureDensityNll(rows.logits, rows.means, rows.scales, rows.y, { reduction: 'none' }))
  const n = targets.length
  return sigmas.map((_, j) => terms.slice(j * n, (j + 1) * n).reduce((a, v) => a + v, 0) / n)
}
