/**
 * Softmax regression studies for the multinomial-logistic-regression note, composed from engine calls: Gaussian blobs
 * from `omai-engine/datasets` (`makeBlobs`, fixed noise per seed so a dragged centre moves its blob rigidly) and the
 * engine's multinomial logit (`multinomial` from `omai-engine/linear`, Newton steps with the exact Hessian).
 */

import { makeBlobs } from 'omai-engine/datasets'
import { multinomial } from 'omai-engine/linear'
import { keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

const flat = (v: Parameters<typeof toFlat>[0]): number[] => Array.from(toFlat(v))

/** The grid of the probability maps: G × G points on [−BOX, BOX]². */
export const BOX = 5
export const G = Array.from({ length: 61 }, (_, i) => -BOX + (2 * BOX * i) / 60)

/** Inputs of {@link softmaxStudy}. */
export type SoftmaxInput = {
  /** The three class centres. */
  centres: [number, number][]
  /** The standard deviation of every blob. */
  sd: number
  /** Points per class. */
  n: number
  /** The ridge penalty per unit weight; 0 fits the unpenalised model with class 1 as the baseline. */
  alpha: number
  seed: number
}

/** What {@link softmaxStudy} returns. */
export type SoftmaxResult = {
  /** The points of each class. */
  classes: { x1: number[]; x2: number[] }[]
  /** probabilities[k][r][c]: P(y = k | x) at (G[c], G[r]); rows run bottom-up. */
  probabilities: number[][][]
  /** Weights [K][2] and intercepts [K]; row 0 is zero for the unpenalised fit. */
  coef: number[][]
  intercept: number[]
  iterations: number
  converged: boolean
  accuracy: number
  /** The mean cross-entropy −ℓ/n on the training points. */
  crossEntropy: number
  /** The Frobenius norm of the slope matrix. */
  weightNorm: number
}

/**
 * Three Gaussian blobs at the given centres, a multinomial logistic regression fitted to them by the engine, and its
 * class probabilities on the grid.
 */
export function softmaxStudy(input: SoftmaxInput): SoftmaxResult {
  const { centres, sd, n, alpha, seed } = input
  const K = centres.length
  const { data } = makeBlobs(keyFromPath(61, seed), { centers: centres, counts: centres.map(() => n), sd })
  const xs = flat(data.x)
  const y = flat(data.y)
  const x = y.map((_, i) => [xs[2 * i] ?? 0, xs[2 * i + 1] ?? 0])
  const fit = multinomial({ alpha, maxIter: 60 }).fit({ x, y })
  const p = fit.params
  const train = flat(fit.predictProba(x))
  let correct = 0
  let ce = 0
  y.forEach((c, i) => {
    const row = train.slice(i * K, (i + 1) * K)
    const best = row.indexOf(Math.max(...row))
    if (best === c) correct++
    ce -= Math.log(Math.max(row[c] ?? 0, 1e-300))
  })
  const grid = G.flatMap((g2) => G.map((g1) => [g1, g2]))
  const probs = flat(fit.predictProba(grid))
  const probabilities = Array.from({ length: K }, (_, k) =>
    G.map((_, r) => G.map((_, c) => probs[(r * G.length + c) * K + k] ?? 0)),
  )
  const classes = Array.from({ length: K }, (_, k) => {
    const idx = y.flatMap((c, i) => (c === k ? [i] : []))
    return { x1: idx.map((i) => x[i]?.[0] ?? 0), x2: idx.map((i) => x[i]?.[1] ?? 0) }
  })
  return {
    classes,
    probabilities,
    coef: p.coef.map((r) => [...r]),
    intercept: [...p.intercept],
    iterations: p.iterations,
    converged: p.converged,
    accuracy: correct / y.length,
    crossEntropy: ce / y.length,
    weightNorm: Math.sqrt(p.coef.flat().reduce((s, v) => s + v * v, 0)),
  }
}
