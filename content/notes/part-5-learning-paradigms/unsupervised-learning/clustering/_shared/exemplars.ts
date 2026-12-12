/**
 * Figure code for affinity propagation, composed from omai-engine calls: the similarities (`affinitySimilarities`, negative
 * squared distances with the preference on the diagonal and scikit-learn's tie-breaking noise), the damped message
 * rounds (`affinityPropagationAlgorithm` through `iterate`) and the exemplars of each round (`affinityExemplars`).
 */
import { affinityExemplars, affinityPropagationAlgorithm, affinitySimilarities } from 'omai-engine/cluster'
import { keyFromPath } from 'omai-engine/random'
import { iterate } from 'omai-engine/trace'

export type Vec2 = [number, number]

/** Ten hand-placed points: four at the lower left, four at the right, two at the top. */
export const AP_POINTS: Vec2[] = [
  [1, 1],
  [1.6, 2],
  [2.2, 1.1],
  [1.4, 1.5],
  [6, 5],
  [6.6, 6],
  [7.2, 5.1],
  [5.8, 6.1],
  [2, 7],
  [2.9, 7.6],
]

/** One round of messages: responsibilities and availabilities (`[n][n]`), and the exemplars and labels they imply. */
export interface ApRound {
  readonly r: number[][]
  readonly a: number[][]
  /** Rows whose self-responsibility plus self-availability is positive (empty before any emerge). */
  readonly exemplars: number[]
  /** The exemplar row of each row (-1 while there are none). */
  readonly exemplarOf: number[]
}

const square = (flat: readonly number[], n: number) =>
  Array.from({ length: n }, (_, i) => flat.slice(i * n, (i + 1) * n))

/** The number of exemplars affinity propagation ends with at each preference of a grid. */
export function exemplarCounts(points: Vec2[], preferences: readonly number[], damping: number): number[] {
  return preferences.map((p) => {
    const { rounds } = apTrace(points, p, damping)
    return rounds[rounds.length - 1].exemplars.length
  })
}

/**
 * Every round of affinity propagation on the points, from zero messages to convergence (the exemplar set unchanged
 * for 15 rounds) or 200 rounds, and the median similarity, the default preference.
 */
export function apTrace(points: Vec2[], preference: number, damping: number): { rounds: ApRound[]; median: number } {
  const n = points.length
  const noiseKey = keyFromPath(0, 1)
  const sim = affinitySimilarities(points, { preference, noiseKey })
  // The default preference: the median similarity, as affinitySimilarities puts it on the diagonal.
  const median = affinitySimilarities(points).plain[0]
  const rounds: ApRound[] = []
  for (const { state } of iterate(affinityPropagationAlgorithm(sim.s, n, { damping }), { maxSteps: 200 })) {
    const any = Array.from({ length: n }, (_, k) => state.r[k * n + k] + state.a[k * n + k] > 0).includes(true)
    const ex = any ? affinityExemplars(state, sim.s, n) : { exemplars: [], labels: [] }
    rounds.push({
      r: square(state.r, n),
      a: square(state.a, n),
      exemplars: ex.exemplars,
      exemplarOf: any ? ex.labels.map((l) => ex.exemplars[l] ?? -1) : Array.from({ length: n }, () => -1),
    })
  }
  return { rounds, median }
}
