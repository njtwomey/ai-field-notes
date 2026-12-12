/**
 * The Euclidean side of the tree-distortion figure, run in the stage worker: metric multidimensional scaling of a
 * balanced tree's hop distances in 1 to 8 dimensions (omai-engine `classicalMds` for the start, then SMACOF by
 * `smacofAlgorithm`), and the average and worst-case distortion of each embedding.
 */

import { classicalMds, smacofAlgorithm } from 'omai-engine/manifold'
import { keyFromPath, normal } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'
import { runAlgorithm } from 'omai-engine/trace'
import { balancedTreeOf, distortion } from '../_shared/hyperbolic'

/** Which tree, and which dimensions to embed it in. */
export interface EuclideanSweepInput {
  readonly branching: number
  readonly depth: number
  readonly dimensions: number[]
  readonly seed: number
}

/** The distortion of the metric MDS embedding in each dimension, and the two-dimensional embedding itself. */
export interface EuclideanSweepResult {
  readonly input: EuclideanSweepInput
  readonly dimensions: number[]
  readonly average: number[]
  readonly worst: number[]
  /** The embedding in two dimensions, `[n, 2]`. */
  readonly plane: number[][]
  /** The tree's edges (parent, child) and which nodes are leaves, for drawing the plane. */
  readonly edges: [number, number][]
  readonly isLeaf: boolean[]
}

/**
 * Metric MDS of the tree in each dimension. The start is classical MDS plus a small seeded jitter, because classical
 * MDS places sibling leaves on the same point and SMACOF cannot separate points that coincide exactly.
 */
export function euclideanSweep(input: EuclideanSweepInput, progress: (fraction: number) => void): EuclideanSweepResult {
  const tree = balancedTreeOf(input.branching, input.depth)
  const flat = tree.distances.flat()
  const dimensions = input.dimensions.filter((k) => k >= 1 && k <= tree.n)
  const average: number[] = []
  const worst: number[] = []
  let plane: number[][] = []
  dimensions.forEach((k, j) => {
    const start = classicalMds(tree.distances, k).embedding
    const jitter = toArray(normal(keyFromPath(input.seed, k), [tree.n, k])) as number[][]
    const init = start.map((row, i) => row.map((v, c) => v + 0.01 * jitter[i][c]))
    const fitted = runAlgorithm(smacofAlgorithm(flat, init), { maxSteps: 300 }).state.x
    const d = distortion(tree.distances, fitted, 'euclidean')
    average.push(d.average)
    worst.push(d.worst)
    if (k === 2) plane = fitted.map((row) => [...row])
    progress((j + 1) / dimensions.length)
  })
  const isLeaf = tree.children.map((c) => c.length === 0)
  return { input, dimensions, average, worst, plane, edges: tree.edges, isLeaf }
}
