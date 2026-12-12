/**
 * Multi-output GP regression on one-dimensional inputs for the figure of the multi-output note: the intrinsic
 * coregionalisation model k((x, i), (x', j)) = B_ij k(x, x') built from omai-engine kernels, fitted with
 * `gpRegression` and scored with `logMarginalLikelihood`. Each input row is (x, output index). The coregionalisation
 * kernel stands in for a missing engine kernel (OMAI_ENGINE_GAPS.md, gaussian-processes-1, `coregionalisationKernel`).
 */

import { gpRegression, logMarginalLikelihood } from 'omai-engine/gp'
import { defineKernel, onDimensions, productKernel, rbfKernel, type Kernel } from 'omai-engine/kernels'
import { Generator, keyFromPath } from 'omai-engine/random'
import {
  cast,
  linspace,
  matmul,
  oneHot,
  reshape,
  take,
  tensor,
  toFlat,
  transpose,
  type Value,
} from 'omai-engine/tensor'

/**
 * The output covariance as a kernel on the output index: k(i, j) = B_ij, computed as E_x B E_yᵀ with one-hot rows E.
 *
 * @param b - The Q × Q output covariance matrix B (symmetric positive semi-definite), held fixed.
 * @returns A kernel on one column of output indices 0, …, Q − 1.
 */
export function outputCovarianceKernel(b: readonly (readonly number[])[]): Kernel {
  const q = b.length
  const indicator = (x: Value) => oneHot(cast(reshape(take(x, [0], 1), [-1]), 'int32'), q)
  return defineKernel({
    name: 'output-covariance',
    params: { b: tensor(b.map((row) => [...row])) },
    constraints: { b: 'fixed' },
    matrix: (p, x, y) => matmul(matmul(indicator(x), p.b), transpose(indicator(y ?? x))),
  })
}

/**
 * The intrinsic coregionalisation model: B ⊗ k, a base kernel on column 0 times the output covariance on column 1.
 *
 * @param base - The kernel on the inputs.
 * @param b - The output covariance matrix B.
 * @returns The kernel on rows (x, output index).
 */
export function coregionalisationKernel(base: Kernel, b: readonly (readonly number[])[]): Kernel {
  return productKernel(onDimensions(base, [0]), onDimensions(outputCovarianceKernel(b), [1]))
}

/** The two outputs: f₁(x) = sin(x) and f₂(x) = sin(x − 0.5), whose correlation at the same x averages cos 0.5 = 0.88. */
export const outputTruth = [(x: number) => Math.sin(x), (x: number) => Math.sin(x - 0.5)] as const

/** The gap in the observations of output 2. */
export const GAP: [number, number] = [3.5, 7]

/** Noisy observations of both outputs on [0, 10], output 2 missing in {@link GAP}. */
export interface MultiOutputData {
  readonly x: number[][]
  readonly y: number[]
}

/**
 * 20 noisy observations of each output (noise sd 0.1), with output 2's inside the gap removed.
 *
 * @param seed - The data seed.
 * @returns Rows (x, output) and targets.
 */
export function multiOutputData(seed: number): MultiOutputData {
  const g = new Generator(keyFromPath(0, 4300, seed))
  const x: number[][] = []
  const y: number[] = []
  for (const output of [0, 1]) {
    const xs = toFlat(g.uniform([20], 0, 10))
    const e = toFlat(g.normal([20]))
    xs.forEach((v, i) => {
      if (output === 1 && v > GAP[0] && v < GAP[1]) return
      x.push([v, output])
      y.push(outputTruth[output](v) + 0.1 * e[i])
    })
  }
  return { x, y }
}

/** The prediction grid. */
export const MO_GRID = toFlat(linspace(0, 10, 101))
const NOISE = 0.01

/** The ICM kernel of the figure: squared exponential (ℓ = 1, σ_f = 1) times B = [[1, ρ], [ρ, 1]]. */
const icm = (rho: number) =>
  coregionalisationKernel(rbfKernel({ lengthScale: 1 }), [
    [1, rho],
    [rho, 1],
  ])

/** The posterior of both outputs on {@link MO_GRID}, and the log marginal likelihood. */
export interface MultiOutputFit {
  readonly mean: [number[], number[]]
  readonly sd: [number[], number[]]
  readonly logMarginal: number
}

/**
 * The ICM posterior of both outputs for output correlation ρ, with the hyperparameters held fixed.
 *
 * @param data - The observations.
 * @param rho - Output correlation ρ in (−1, 1).
 * @returns Means and sds per output, and the log marginal likelihood.
 */
export function multiOutputFit(data: MultiOutputData, rho: number): MultiOutputFit {
  const fitted = gpRegression.with({ kernel: icm(rho), alpha: NOISE, optimise: false }).fit({ x: data.x, y: data.y })
  const out = [0, 1].map((o) => fitted.predictWithStd(MO_GRID.map((v) => [v, o])))
  return {
    mean: [toFlat(out[0].mean), toFlat(out[1].mean)],
    sd: [toFlat(out[0].std), toFlat(out[1].std)],
    logMarginal: logMarginalLikelihood(icm(rho), data.x, data.y, { alpha: NOISE }).value,
  }
}

/**
 * The log marginal likelihood against ρ.
 *
 * @param data - The observations.
 * @param rhos - The correlations to evaluate.
 * @returns ln p(y | ρ) at each.
 */
export function logMarginalCurve(data: MultiOutputData, rhos: readonly number[]): number[] {
  return rhos.map((rho) => logMarginalLikelihood(icm(rho), data.x, data.y, { alpha: NOISE }).value)
}
