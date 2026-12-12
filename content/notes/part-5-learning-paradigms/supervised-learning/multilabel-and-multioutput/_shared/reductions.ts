/**
 * Multilabel meta-estimators composed from omai-engine's `classifierChain` and `labelPowerset`. They stand in for
 * engine functions that do not exist yet (`ensembleOfChains` and `rakel`, sketched in OMAI_ENGINE_GAPS.md): each
 * fits the engine's reduction several times and combines the members' outputs.
 */
import { classifierChain, type Estimator, labelPowerset } from 'omai-engine/learn'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'

/** A fitted multilabel model reduced to what the figures need: label probabilities or votes `[m][labels]`. */
export interface LabelScorer {
  readonly scores: (x: number[][]) => number[][]
}

/** A fitted engine chain: its 0/1 predictions and its label probabilities. */
export type FittedChain = ReturnType<ReturnType<typeof classifierChain>['fit']>

/** Every ordering of `0..n-1`, in lexicographic order. */
export function permutations(n: number): number[][] {
  if (n <= 1) return [[0].slice(0, n)]
  const out: number[][] = []
  for (const rest of permutations(n - 1))
    for (let at = 0; at <= rest.length; at++) out.push([...rest.slice(0, at), n - 1, ...rest.slice(at)])
  return out.sort((a, b) => {
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return a[i] - b[i]
    return 0
  })
}

/**
 * An ensemble of classifier chains (Read et al.): one engine `classifierChain` per order, fitted on all rows; the
 * ensemble's label probabilities are the mean of the chains' `predictProba`. Stands in for a missing engine
 * `ensembleOfChains(base, { orders | chains, seed })`.
 */
export function ensembleOfChains(
  base: () => Estimator,
  orders: readonly (readonly number[])[],
  data: { x: number[][]; y: number[][] },
): LabelScorer & { readonly chains: FittedChain[] } {
  const chains = orders.map((order) => classifierChain(base(), { order }).fit(data))
  return {
    chains,
    scores: (x) => {
      const each = chains.map((c) => {
        const proba = c.predictProba
        if (!proba) throw new Error('ensembleOfChains: the base classifier has no predictProba')
        return toArray(proba(x)) as number[][]
      })
      return each[0].map((row, i) => row.map((_, j) => each.reduce((s, p) => s + p[i][j], 0) / each.length))
    },
  }
}

/**
 * The label subsets of a RAkEL ensemble: `sets` subsets of `k` distinct labels out of `0..labels-1`, each sorted. They
 * are cut in turn from a stream of random permutations of the labels, so every label is covered as evenly as possible
 * (each appears in about `sets k / labels` subsets).
 */
export function labelsets(labels: number, k: number, sets: number, seed: number): number[][] {
  const out: number[][] = []
  let stream: number[] = []
  let draw = 0
  while (out.length < sets) {
    const subset: number[] = []
    while (subset.length < Math.min(k, labels)) {
      if (stream.length === 0)
        stream = Array.from(toFlat(new Generator(keyFromPath(seed, draw++)).permutation(labels)), Number)
      const next = stream.shift() as number
      if (!subset.includes(next)) subset.push(next)
    }
    out.push(subset.sort((a, b) => a - b))
  }
  return out
}

/**
 * Random k-labelsets (RAkEL, Tsoumakas, Katakis and Vlahavas): one engine `labelPowerset` per label subset, each
 * trained on its subset's columns. A label's score is the share of the subsets containing it whose predicted
 * combination includes it; labels in no subset score 0. Stands in for a missing engine `rakel(base, { k, sets, seed })`.
 */
export function rakel(
  base: () => Estimator,
  subsets: readonly (readonly number[])[],
  data: { x: number[][]; y: number[][] },
): LabelScorer {
  const labels = data.y[0]?.length ?? 0
  const models = subsets.map((cols) =>
    labelPowerset(base()).fit({ x: data.x, y: data.y.map((row) => cols.map((c) => row[c])) }),
  )
  return {
    scores: (x) => {
      const votes = x.map(() => new Array<number>(labels).fill(0))
      const seen = new Array<number>(labels).fill(0)
      for (const cols of subsets) for (const c of cols) seen[c]++
      models.forEach((m, s) => {
        const pred = toArray(m.predict(x)) as number[][]
        pred.forEach((row, i) => row.forEach((v, j) => (votes[i][subsets[s][j]] += v)))
      })
      return votes.map((row) => row.map((v, j) => (seen[j] > 0 ? v / seen[j] : 0)))
    },
  }
}

/** Threshold label scores into a 0/1 matrix. */
export const decide = (scores: number[][], threshold = 0.5): number[][] =>
  scores.map((row) => row.map((v) => (v >= threshold ? 1 : 0)))
