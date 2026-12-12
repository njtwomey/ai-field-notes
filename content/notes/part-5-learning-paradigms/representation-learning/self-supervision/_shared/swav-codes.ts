/**
 * SwAV's code computation on a toy batch, for the clustering-based-self-supervision note. Embeddings and prototypes are
 * unit vectors in the plane (angles); the score of point i and prototype k is their cosine. Step 0 is the per-point
 * softmax of the scores at temperature epsilon, which follows the data's imbalance. Step t is the entropic transport
 * plan after t Sinkhorn iterations (engine `sinkhorn`, log domain) with every point weighted 1 / B and every prototype
 * 1 / K, scaled by B so that each point's code sums to 1: the equipartition constraint of SwAV.
 */
import { sinkhorn } from 'omai-engine/optim'
import { Generator, keyFromPath } from 'omai-engine/random'
import { softmax, tensor, toArray, toFlat } from 'omai-engine/tensor'

/** Batch size of the toy. */
export const BATCH = 30
/** Number of prototypes. */
export const PROTOTYPES = 3

/** Angles of a lopsided batch: about two thirds of the points crowd near one direction, the rest spread round. */
export function batchAngles(seed: number): number[] {
  const g = new Generator(keyFromPath(seed, 31))
  const pick = toFlat(g.uniform([BATCH]))
  const near = toFlat(g.normal([BATCH], 0.5, 0.45))
  const spread = toFlat(g.uniform([BATCH], 0, 2 * Math.PI))
  return pick.map((u, i) => (u < 0.65 ? (near[i] ?? 0) : (spread[i] ?? 0)))
}

/** Cosine scores between points and prototypes, both given as angles. */
export function scores(points: readonly number[], prototypes: readonly number[]): number[][] {
  return points.map((a) => prototypes.map((p) => Math.cos(a - p)))
}

/** Codes of every point at every step 0..iterations: trace[t][i][k], each row summing to 1. */
export function codeTrace(
  points: readonly number[],
  prototypes: readonly number[],
  epsilon: number,
  iterations: number,
) {
  const s = scores(points, prototypes)
  const b = points.length
  const k = prototypes.length
  const first = toArray(softmax(tensor(s.map((row) => row.map((v) => v / epsilon))), -1)) as number[][]
  const trace: number[][][] = [first]
  const cost = s.map((row) => row.map((v) => -v))
  for (let t = 1; t <= iterations; t++) {
    const plan = sinkhorn(new Array<number>(b).fill(1 / b), new Array<number>(k).fill(1 / k), cost, epsilon, {
      tol: 0,
      maxIterations: t,
    }).plan
    trace.push((toArray(plan) as number[][]).map((row) => row.map((v) => v * b)))
  }
  return trace
}

/** Share of the batch's code mass on each prototype. */
export function prototypeMass(codes: readonly (readonly number[])[]): number[] {
  const k = codes[0]?.length ?? 0
  return Array.from({ length: k }, (_, j) => codes.reduce((s, row) => s + (row[j] ?? 0), 0) / Math.max(1, codes.length))
}

/** Mean entropy of the codes, in nats. */
export function meanEntropy(codes: readonly (readonly number[])[]): number {
  const h = codes.map((row) => -row.reduce((s, p) => s + (p > 0 ? p * Math.log(p) : 0), 0))
  return h.reduce((a, v) => a + v, 0) / Math.max(1, h.length)
}

/** Index of the largest entry of each code. */
export function assignments(codes: readonly (readonly number[])[]): number[] {
  return codes.map((row) => row.reduce((best, v, j) => (v > (row[best] ?? -Infinity) ? j : best), 0))
}
