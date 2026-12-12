/**
 * Figure code for kernel k-means: two concentric rings (`circles`), k-means in the plane (`kMeans`), and kernel
 * k-means with an RBF kernel (`pairwiseKernels`) run step by step (`kernelKMeansAlgorithm` through `iterate`) from
 * k-means++ labels (`initialCentres`, `nearestCentres`) or from the spectral relaxation (`spectralRelaxation`). The
 * objective of any labelling comes from `featureSpaceDistances`.
 */
import {
  featureSpaceDistances,
  initialCentres,
  kernelKMeansAlgorithm,
  kMeans,
  nearestCentres,
  spectralRelaxation,
} from 'omai-engine/cluster'
import { generate } from 'omai-engine/data'
import { circles } from 'omai-engine/datasets'
import { pairwiseKernels } from 'omai-engine/kernels'
import { adjustedRandScore } from 'omai-engine/metrics'
import { keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

export type KernelStart = 'k-means++' | 'spectral'

export const KERNEL_START_OPTIONS = [
  { value: 'k-means++', label: 'k-means++ labels in the plane' },
  { value: 'spectral', label: 'spectral relaxation' },
] as const satisfies readonly { value: KernelStart; label: string }[]

/** 200 points on two concentric rings (radius 1 and `factor`), Gaussian noise 0.05, and the ring of each point. */
export function rings(factor: number, seed: number): { x: number[][]; y: number[] } {
  const d = generate(circles, { knobs: { n: 200, factor, noise: 0.05 }, key: keyFromPath(0, seed) }).data
  return { x: toArray(d.x) as number[][], y: Array.from(toFlat(d.y), Number) }
}

/** k-means with k = 2 in the plane, five k-means++ starts. */
export function planeKMeans(x: number[][], seed: number): number[] {
  return kMeans.with({ nClusters: 2, nInit: 5 }).fit({ x }, { key: keyFromPath(1, seed) }).params.labels
}

/** The RBF Gram matrix exp(−γ‖xᵢ − xⱼ‖²), flat `[n, n]`. */
export function rbfGram(x: number[][], gamma: number): number[] {
  return Array.from(toFlat(pairwiseKernels(x, undefined, 'rbf', { gamma })))
}

/** The kernel k-means objective of a labelling: the summed feature-space squared distance to the cluster means. */
export function featureObjective(gram: number[], n: number, labels: number[], k = 2): number {
  const diag = Array.from({ length: n }, (_, i) => gram[i * n + i])
  const d = featureSpaceDistances(diag, gram, gram, labels, k)
  return labels.reduce((s, l, i) => s + d[i * k + l], 0)
}

/** One state of a kernel k-means run: the labels, their objective and their agreement with the rings. */
export interface KernelState {
  readonly labels: number[]
  readonly objective: number
  readonly ari: number
}

/**
 * Kernel k-means from `starts` different seeds: how many end on the rings (ARI above 0.9), and the ARI of the run with
 * the lowest objective, which is the one a fit with restarts returns.
 */
export function startsStudy(
  x: number[][],
  y: number[],
  gamma: number,
  start: KernelStart,
  starts: number,
): { onRings: number; bestAri: number } {
  let onRings = 0
  let best = { objective: Infinity, ari: 0 }
  for (let s = 0; s < starts; s++) {
    const { states } = kernelKMeansTrace(x, y, gamma, start, s)
    const last = states[states.length - 1]
    if (last.ari > 0.9) onRings++
    if (last.objective < best.objective) best = { objective: last.objective, ari: last.ari }
  }
  return { onRings, bestAri: best.ari }
}

/** Kernel k-means with k = 2 from the chosen start, every labelling from the start to convergence (at most 50 steps). */
export function kernelKMeansTrace(
  x: number[][],
  y: number[],
  gamma: number,
  start: KernelStart,
  seed: number,
): { states: KernelState[]; truthObjective: number } {
  const n = x.length
  const gram = rbfGram(x, gamma)
  const key = keyFromPath(2, seed)
  const initial =
    start === 'spectral'
      ? spectralRelaxation(gram, n, 2, key)
      : nearestCentres(x, initialCentres(x, 2, 'k-means++', key)).labels
  const state = (labels: number[]): KernelState => ({
    labels,
    objective: featureObjective(gram, n, labels),
    ari: adjustedRandScore(y, labels).estimate.value,
  })
  const states: KernelState[] = [state(initial)]
  for (const { state: s } of iterate(kernelKMeansAlgorithm(gram, n, initial, 2), { maxSteps: 50 })) {
    const last = states[states.length - 1].labels
    if (s.labels.some((l, i) => l !== last[i])) states.push(state(s.labels))
  }
  return { states, truthObjective: featureObjective(gram, n, y) }
}
