/**
 * Recall quality against load for the Hopfield comparison figure, composed from omai-engine calls: for P = 1 to
 * `maxPatterns` random ±1 patterns of N units, the mean overlap with the cued (first) pattern after classical recall
 * run to a fixed point, and after one modern update (its signs), from cues with each unit flipped with probability
 * `flip`.
 */

import { classicalMemory, hopfieldRecallAlgorithm, hopfieldWeights, modernHopfieldUpdate } from 'omai-engine/nn/blocks'
import { Generator, keyFromPath } from 'omai-engine/random'
import { tensor, toFlat } from 'omai-engine/tensor'
import { runAlgorithm } from 'omai-engine/trace'

/** Options of {@link capacityCurve}. */
export type CapacityOptions = { units: number; maxPatterns: number; trials: number; flip: number; beta: number }

/** The loads P and the mean final overlap with the cued pattern of each memory. */
export type CapacityCurve = { patterns: number[]; classical: number[]; modern: number[] }

const overlap = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  let d = 0
  for (let i = 0; i < a.length; i++) d += a[i] * b[i]
  return d / a.length
}

export function capacityCurve(seed: number, options: CapacityOptions): CapacityCurve {
  const { units: N, maxPatterns, trials, flip, beta } = options
  const out: CapacityCurve = { patterns: [], classical: [], modern: [] }
  for (let P = 1; P <= maxPatterns; P++) {
    let c = 0
    let m = 0
    for (let t = 0; t < trials; t++) {
      const g = new Generator(keyFromPath(seed, 'capacity', P, t))
      const X = toFlat(g.uniform([P * N])).map((v) => (v < 0.5 ? -1 : 1))
      const stored = tensor(Array.from({ length: P }, (_, k) => X.slice(k * N, (k + 1) * N)))
      const target = X.slice(0, N)
      const u = toFlat(g.uniform([N]))
      const cue = target.map((v, i) => (u[i] < flip ? -v : v))
      const recalled = runAlgorithm(hopfieldRecallAlgorithm(classicalMemory(hopfieldWeights(stored)), cue), {
        maxSteps: 20 * N,
      }).state.state
      c += overlap(target, recalled) / trials
      m += overlap(target, toFlat(modernHopfieldUpdate(stored, cue, beta)).map(Math.sign)) / trials
    }
    out.patterns.push(P)
    out.classical.push(c)
    out.modern.push(m)
  }
  return out
}
