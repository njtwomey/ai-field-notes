/**
 * The corpus-curation study of the self-supervised-data-design note. An unlabelled pool holds ten concepts with
 * long-tailed frequencies; a curation rule picks a pretraining subset from it; a prototype layer is pretrained on the
 * subset; a nearest-prototype probe with five labels per concept then measures what the prototypes learnt.
 *
 * The pool is ten isotropic Gaussian blobs (engine `makeBlobs`, standard deviation 1) on a ring of radius 6.5, so
 * neighbouring concepts are 4 apart and overlap a little. Concept k has round(600 (k + 1)^-alpha) rows (at least 4),
 * so concept 0 is the head and concepts 5 to 9 are the tail. An optional burst adds 300 near-copies of one point in
 * concept 7 (standard deviation 0.06), the way a web crawl repeats a template image.
 *
 * The prototype layer is k-means (engine `kMeans`) on the subset: the uniform-cluster objective that SwAV, DINO and
 * MSN share with k-means (Assran et al. 2022). Curation rules: a uniform random subset (engine `choice`); k-means
 * on the pool with even sampling per cluster (one level); hierarchical k-means, k-means on the centroids of a first
 * k-means with even sampling per top cluster and then per child (Vo et al. 2024, two levels, no resampling steps); and
 * an oracle that samples evenly per true concept. The hierarchical rule stands in for a missing engine
 * `hierarchicalKMeans` and `balancedClusterSample` (see OMAI_ENGINE_GAPS.md).
 */
import { kMeans } from 'omai-engine/cluster'
import { makeBlobs } from 'omai-engine/datasets'
import { entropy } from 'omai-engine/information'
import { balancedAccuracyScore } from 'omai-engine/metrics'
import { choice, foldIn, type Key, keyFromPath } from 'omai-engine/random'
import { item, toArray, toFlat } from 'omai-engine/tensor'

/** Number of concepts in the pool. */
export const CONCEPTS = 10
/** Concepts 0 to HEAD - 1 are the head; the rest are the tail. */
export const HEAD = 5
/** Rows of the most frequent concept. */
export const HEAD_ROWS = 600
/** Rows of the duplicate burst in concept BURST_CONCEPT. */
export const BURST_ROWS = 300
export const BURST_CONCEPT = 7
/** Clusters of the first k-means level, and of the second level of the hierarchical rule. */
export const LEVEL_ONE = 60
export const LEVEL_TWO = 12
/** Labelled rows per concept for the probe, and test rows per concept. */
export const LABELS_PER_CONCEPT = 5
export const TEST_PER_CONCEPT = 60
/** Radius of the ring of concept centres. */
export const RADIUS = 6.5

export type Curation = 'random' | 'kmeans' | 'hierarchical' | 'oracle'

export interface CurationInput {
  /** Exponent of the power law of concept frequencies, in [0, 2.5]. */
  readonly alpha: number
  readonly burst: boolean
  /** Rows in the pretraining subset. */
  readonly budget: number
  /** Prototypes of the pretrained layer. */
  readonly prototypes: number
  readonly method: Curation
  /** Independent curation and pretraining runs averaged in the scores. */
  readonly repeats: number
  readonly seed: number
}

/** Scores of one curation rule, averaged over the repeats. */
export interface CurationScores {
  /** Mean subset rows per concept. */
  readonly share: number[]
  /** exp of the entropy of the subset's concept shares: 1 for one concept, CONCEPTS for an even split. */
  readonly effectiveConcepts: number
  /** Concepts that label at least one prototype. */
  readonly covered: number
  /** Balanced accuracy of the nearest-prototype probe on the test set. */
  readonly balanced: number
  /** Mean recall of the probe on the head and the tail concepts. */
  readonly head: number
  readonly tail: number
}

export interface CurationResult {
  readonly input: CurationInput
  /** The pool: coordinates and concept of each row. */
  readonly poolX: number[]
  readonly poolY: number[]
  readonly poolConcept: number[]
  /** Pool rows per concept (the burst included). */
  readonly poolCounts: number[]
  /** Rows chosen by the first repeat, and its prototypes. */
  readonly chosen: number[]
  readonly prototypeX: number[]
  readonly prototypeY: number[]
  readonly scores: CurationScores
  /** The same scores for a uniform random subset of the same size. */
  readonly random: CurationScores
}

/** Centres of the concepts on a ring, concept k at angle 2 pi k / CONCEPTS. */
export function conceptCentres(): number[][] {
  return Array.from({ length: CONCEPTS }, (_, k) => {
    const a = (2 * Math.PI * k) / CONCEPTS
    return [RADIUS * Math.cos(a), RADIUS * Math.sin(a)]
  })
}

/** Rows per concept under a power law with exponent alpha: round(HEAD_ROWS (k + 1)^-alpha), at least 4. */
export function conceptCounts(alpha: number): number[] {
  return Array.from({ length: CONCEPTS }, (_, k) => Math.max(4, Math.round(HEAD_ROWS * Math.pow(k + 1, -alpha))))
}

/** The unlabelled pool, with the concept of each row kept for scoring only. */
export function makePool(seed: number, alpha: number, burst: boolean): { x: number[][]; concept: number[] } {
  const centres = conceptCentres()
  const pool = makeBlobs(keyFromPath(seed, 'pool'), {
    centers: centres,
    counts: conceptCounts(alpha),
    sd: 1,
    shuffle: false,
  })
  const x = toArray(pool.data.x) as number[][]
  const concept = toFlat(pool.data.y)
  if (!burst) return { x, concept }
  const c = centres[BURST_CONCEPT] ?? [0, 0]
  const copies = makeBlobs(keyFromPath(seed, 'burst'), {
    centers: [[c[0]! + 0.8, c[1]! + 0.3]],
    counts: [BURST_ROWS],
    sd: 0.06,
    shuffle: false,
  })
  return {
    x: x.concat(toArray(copies.data.x) as number[][]),
    concept: concept.concat(Array(BURST_ROWS).fill(BURST_CONCEPT)),
  }
}

/**
 * Split a budget as evenly as possible between groups of the given sizes, never taking more rows than a group has:
 * small groups are taken whole and what they leave is shared among the rest.
 */
export function evenAllocation(sizes: readonly number[], budget: number): number[] {
  const taken = sizes.map(() => 0)
  let left = Math.min(
    budget,
    sizes.reduce((s, v) => s + v, 0),
  )
  let open = sizes.map((_, i) => i).filter((i) => (sizes[i] ?? 0) > 0)
  while (left > 0 && open.length > 0) {
    const share = Math.floor(left / open.length)
    if (share === 0) {
      for (const i of open.slice(0, left)) taken[i] = (taken[i] ?? 0) + 1
      break
    }
    const next: number[] = []
    for (const i of open) {
      const take = Math.min(share, (sizes[i] ?? 0) - (taken[i] ?? 0))
      taken[i] = (taken[i] ?? 0) + take
      left -= take
      if ((taken[i] ?? 0) < (sizes[i] ?? 0)) next.push(i)
    }
    open = next
  }
  return taken
}

function groupRows(labels: readonly number[], k: number): number[][] {
  const groups: number[][] = Array.from({ length: k }, () => [])
  labels.forEach((label, row) => groups[label]?.push(row))
  return groups
}

/** Draw the allocated number of rows from each group, without replacement. */
function drawFromGroups(groups: readonly number[][], allocation: readonly number[], key: Key): number[] {
  const out: number[] = []
  groups.forEach((rows, g) => {
    const m = allocation[g] ?? 0
    if (m === 0) return
    for (const j of toFlat(choice(foldIn(key, g), rows.length, m, { replace: false }))) out.push(rows[j]!)
  })
  return out
}

/** The rows of the pretraining subset chosen by a curation rule. */
export function curate(
  x: number[][],
  concept: readonly number[],
  method: Curation,
  budget: number,
  key: Key,
): number[] {
  if (method === 'random')
    return toFlat(choice(foldIn(key, 0), x.length, Math.min(budget, x.length), { replace: false }))
  if (method === 'oracle') {
    const groups = groupRows(concept, CONCEPTS)
    return drawFromGroups(
      groups,
      evenAllocation(
        groups.map((g) => g.length),
        budget,
      ),
      foldIn(key, 1),
    )
  }
  const first = kMeans
    .with({ nClusters: LEVEL_ONE, nInit: 1 })
    .fit({ x }, { key: foldIn(key, 2), explain: false }).params
  const leaves = groupRows(first.labels, LEVEL_ONE)
  if (method === 'kmeans')
    return drawFromGroups(
      leaves,
      evenAllocation(
        leaves.map((g) => g.length),
        budget,
      ),
      foldIn(key, 3),
    )
  const second = kMeans
    .with({ nClusters: LEVEL_TWO, nInit: 1 })
    .fit({ x: first.centres }, { key: foldIn(key, 4), explain: false }).params
  const children = groupRows(second.labels, LEVEL_TWO)
  const sizes = children.map((ch) => ch.reduce((s, c) => s + (leaves[c]?.length ?? 0), 0))
  const top = evenAllocation(sizes, budget)
  return children.flatMap((ch, t) => {
    const groups = ch.map((c) => leaves[c] ?? [])
    return drawFromGroups(
      groups,
      evenAllocation(
        groups.map((g) => g.length),
        top[t] ?? 0,
      ),
      foldIn(foldIn(key, 5), t),
    )
  })
}

interface RunScores {
  readonly counts: number[]
  readonly covered: number
  readonly balanced: number
  readonly recall: number[]
  readonly centres: number[][]
}

/** Pretrain the prototype layer on a subset and probe it with LABELS_PER_CONCEPT labels per concept. */
function pretrainAndProbe(
  x: number[][],
  concept: readonly number[],
  chosen: readonly number[],
  prototypes: number,
  seed: number,
  key: Key,
): RunScores {
  const subset = chosen.map((i) => x[i]!)
  const layer = kMeans
    .with({ nClusters: Math.min(prototypes, subset.length), nInit: 3 })
    .fit({ x: subset }, { key, explain: false })
  const centres = layer.params.centres
  const labelled = makeBlobs(keyFromPath(seed, 'labelled'), {
    centers: conceptCentres(),
    counts: Array(CONCEPTS).fill(LABELS_PER_CONCEPT),
    sd: 1,
    shuffle: false,
  })
  const votes = centres.map(() => Array(CONCEPTS).fill(0) as number[])
  const labelledY = toFlat(labelled.data.y)
  toFlat(layer.predict(labelled.data.x)).forEach((p, i) => {
    const v = votes[p]
    if (v) v[labelledY[i]!] = (v[labelledY[i]!] ?? 0) + 1
  })
  const prototypeConcept = votes.map((v) => {
    const best = Math.max(...v)
    return best > 0 ? v.indexOf(best) : -1
  })
  const test = makeBlobs(keyFromPath(seed, 'test'), {
    centers: conceptCentres(),
    counts: Array(CONCEPTS).fill(TEST_PER_CONCEPT),
    sd: 1,
    shuffle: false,
  })
  const truth = toFlat(test.data.y)
  const predicted = toFlat(layer.predict(test.data.x)).map((p) => prototypeConcept[p] ?? -1)
  const hits = Array(CONCEPTS).fill(0) as number[]
  truth.forEach((c, i) => {
    if (predicted[i] === c) hits[c] = (hits[c] ?? 0) + 1
  })
  const counts = Array(CONCEPTS).fill(0) as number[]
  for (const i of chosen) counts[concept[i]!] = (counts[concept[i]!] ?? 0) + 1
  return {
    counts,
    covered: new Set(prototypeConcept.filter((c) => c >= 0)).size,
    balanced: balancedAccuracyScore(truth, predicted).estimate.value,
    recall: hits.map((h) => h / TEST_PER_CONCEPT),
    centres,
  }
}

const mean = (v: readonly number[]) => v.reduce((s, a) => s + a, 0) / Math.max(1, v.length)

function summarise(runs: readonly RunScores[]): CurationScores {
  const share = Array.from({ length: CONCEPTS }, (_, k) => mean(runs.map((r) => r.counts[k] ?? 0)))
  return {
    share,
    effectiveConcepts: mean(runs.map((r) => Math.exp(item(entropy(r.counts))))),
    covered: mean(runs.map((r) => r.covered)),
    balanced: mean(runs.map((r) => r.balanced)),
    head: mean(runs.map((r) => mean(r.recall.slice(0, HEAD)))),
    tail: mean(runs.map((r) => mean(r.recall.slice(HEAD)))),
  }
}

/** Curate, pretrain and probe for the chosen rule and for a random subset, over the given repeats. */
export function curationStudy(input: CurationInput, progress?: (fraction: number) => void): CurationResult {
  const { alpha, burst, budget, prototypes, method, repeats, seed } = input
  const pool = makePool(seed, alpha, burst)
  const runs: RunScores[] = []
  const randomRuns: RunScores[] = []
  let chosen: number[] = []
  for (let r = 0; r < repeats; r++) {
    const key = keyFromPath(seed, 'repeat', r)
    const rows = curate(pool.x, pool.concept, method, budget, foldIn(key, 0))
    if (r === 0) chosen = rows
    runs.push(pretrainAndProbe(pool.x, pool.concept, rows, prototypes, seed, foldIn(key, 1)))
    if (method === 'random') randomRuns.push(runs[runs.length - 1]!)
    else {
      const baseline = curate(pool.x, pool.concept, 'random', budget, foldIn(key, 0))
      randomRuns.push(pretrainAndProbe(pool.x, pool.concept, baseline, prototypes, seed, foldIn(key, 1)))
    }
    progress?.((r + 1) / repeats)
  }
  const first = runs[0]
  return {
    input,
    poolX: pool.x.map((p) => p[0]!),
    poolY: pool.x.map((p) => p[1]!),
    poolConcept: pool.concept,
    poolCounts: Array.from({ length: CONCEPTS }, (_, k) => pool.concept.filter((c) => c === k).length),
    chosen,
    prototypeX: first ? first.centres.map((c) => c[0]!) : [],
    prototypeY: first ? first.centres.map((c) => c[1]!) : [],
    scores: summarise(runs),
    random: summarise(randomRuns),
  }
}
