/**
 * Figure code for fuzzy c-means, composed from omai-engine calls: two overlapping Gaussian blobs (`makeBlobs`), a run
 * of `fuzzyCMeansAlgorithm` from given starting centres, and memberships along the line through two centres
 * (`fuzzyMemberships`).
 */
import { fuzzyCMeansAlgorithm, fuzzyMemberships } from 'omai-engine/cluster'
import { makeBlobs } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { runAlgorithm } from 'omai-engine/trace'

export type Vec2 = [number, number]

/** Two unit-variance Gaussian blobs of 60 points each, centred at (0, 0) and (s, 0), with their true labels. */
export function overlappingBlobs(separation: number, seed: number): { points: Vec2[]; labels: number[] } {
  const { data } = makeBlobs(keyFromPath(0, seed), {
    centers: [
      [0, 0],
      [separation, 0],
    ],
    counts: [60, 60],
    sd: 1,
    shuffle: false,
  })
  return {
    points: (toArray(data.x) as number[][]).map((r): Vec2 => [r[0], r[1]]),
    labels: Array.from(toFlat(data.y), Number),
  }
}

/** The result of one fuzzy c-means run: centres, memberships `[n][c]`, the objective and the steps taken. */
export interface FuzzyRun {
  readonly centres: Vec2[]
  readonly memberships: number[][]
  readonly objective: number
  readonly steps: number
}

/** Fuzzy c-means from the given starting centres with fuzzifier m, to a centre shift below 1e-6 (at most 300 steps). */
export function fuzzyRun(points: Vec2[], start: Vec2[], m: number): FuzzyRun {
  const out = runAlgorithm(fuzzyCMeansAlgorithm(points, start, m, 1e-6), { maxSteps: 300 })
  const c = start.length
  const u = out.state.memberships
  return {
    centres: out.state.centres.map((v): Vec2 => [v[0], v[1]]),
    memberships: points.map((_, i) => u.slice(i * c, (i + 1) * c)),
    objective: out.state.objective,
    steps: out.steps,
  }
}

/**
 * The membership in the first of two centres along the line through them: at positions s (in units of the distance
 * between the centres, 0 at the first and 1 at the second), for fuzzifier m.
 */
export function membershipProfile(centres: Vec2[], m: number, positions: readonly number[]): number[] {
  const [a, b] = centres
  const line = positions.map((s) => [a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1])])
  const u = fuzzyMemberships(line, centres, m).memberships
  return positions.map((_, i) => u[i * 2])
}

/** Bezdek's partition coefficient: the mean of the squared memberships, from 1/c (all equal) to 1 (hard). */
export function partitionCoefficient(memberships: number[][]): number {
  return memberships.reduce((s, r) => s + r.reduce((a, v) => a + v * v, 0), 0) / memberships.length
}
