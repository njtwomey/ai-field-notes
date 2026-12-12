/**
 * Constrained clustering for the semi-supervised clustering note, composed from engine calls: the closure of
 * must-link and cannot-link constraints (must-link groups as the connected components of the must-link graph,
 * cannot-links lifted to whole groups; Wagstaff et al., 2001), Lloyd's algorithm with a constrained assignment step
 * (COP-k-means, which fails when a point has no legal cluster, or PCK-means, which pays w per broken constraint;
 * Basu et al., 2004), and relevant component analysis (Bar-Hillel et al., 2005), the whitening by the within-chunklet
 * covariance. The engine's `copKMeansAlgorithm` relaxes an infeasible point instead of failing, and has no PCK-means
 * and no RCA, so the steps are composed here.
 */
import { graph, connectedComponents } from 'omai-engine/graph'
import { eigh } from 'omai-engine/numerics/linalg'
import { cdist } from 'omai-engine/numerics/geometry'
import { matmul, mean, take, toArray, toFlat, transpose, type Value } from 'omai-engine/tensor'

/** A pair of point indices. */
export type ConstraintPair = readonly [number, number]

/** The closed constraints: each point's group, the groups, and every point's must-link and cannot-link partners. */
export interface ConstraintClosure {
  readonly group: Int32Array
  readonly members: readonly (readonly number[])[]
  readonly mustLink: readonly (readonly number[])[]
  readonly cannotLink: readonly (readonly number[])[]
  /** False when a cannot-link joins two points of one must-link group. */
  readonly consistent: boolean
}

/**
 * Must-linked points joined into groups (the connected components of the must-link graph), and cannot-links lifted
 * to whole groups. A cannot-link inside a group makes the constraints inconsistent, which is reported, not thrown.
 */
export function constraintClosure(
  n: number,
  mustLink: readonly ConstraintPair[],
  cannotLink: readonly ConstraintPair[],
): ConstraintClosure {
  const parts = connectedComponents(
    graph(
      mustLink.map(([a, b]) => [a, b]),
      { nodes: n },
    ),
  )
  const group = Int32Array.from(parts.labels)
  const members = parts.components
  const apart = members.map(() => new Set<number>())
  let consistent = true
  for (const [a, b] of cannotLink) {
    const ga = group[a]
    const gb = group[b]
    if (ga === gb) consistent = false
    else {
      apart[ga].add(gb)
      apart[gb].add(ga)
    }
  }
  return {
    group,
    members,
    mustLink: Array.from({ length: n }, (_, i) => members[group[i]].filter((j) => j !== i)),
    cannotLink: Array.from({ length: n }, (_, i) => [...apart[group[i]]].flatMap((g) => members[g])),
    consistent,
  }
}

/** One state of constrained k-means: centroids, labels (−1 for a point left unplaced) and whether it failed. */
export interface ConstrainedKMeansState {
  readonly t: number
  readonly centroids: number[][]
  readonly labels: Int32Array
  readonly failed: boolean
  readonly converged: boolean
}

/** Options of {@link constrainedKMeansTrace}. */
export interface ConstrainedKMeansOptions {
  /** `cop`: no broken constraint allowed; `pck`: half the squared distance plus `weight` per broken constraint. */
  readonly rule: 'cop' | 'pck'
  readonly weight: number
  readonly mustLink: readonly ConstraintPair[]
  readonly cannotLink: readonly ConstraintPair[]
}

/**
 * Lloyd's algorithm with a constrained assignment, from given centroids: state 0 is the first assignment, each later
 * state moves the centroids to their cluster means and assigns again, until the labels stop changing or COP-k-means
 * fails. Points are assigned in index order; under `pck` a point not yet visited in a pass keeps its previous label
 * when its partners are checked.
 */
export function constrainedKMeansTrace(
  rows: readonly (readonly number[])[],
  start: readonly (readonly number[])[],
  options: ConstrainedKMeansOptions,
  maxSteps: number,
): ConstrainedKMeansState[] {
  const n = rows.length
  const k = start.length
  const closure = constraintClosure(n, options.mustLink, options.cannotLink)
  const assign = (centroids: readonly (readonly number[])[], previous: Int32Array | null) => {
    const dist2 = toFlat(cdist(rows as number[][], centroids as number[][], 'sqeuclidean'))
    const labels = new Int32Array(n).fill(-2)
    const partner = (j: number) =>
      labels[j] !== -2 ? labels[j] : options.rule === 'pck' && previous ? previous[j] : -2
    let failed = false
    for (let i = 0; i < n; i++) {
      if (failed) {
        labels[i] = -1
        continue
      }
      let best = -1
      let bestCost = Infinity
      for (let h = 0; h < k; h++) {
        let broken = 0
        for (const j of closure.mustLink[i]) {
          const l = partner(j)
          if (l >= 0 && l !== h) broken++
        }
        for (const j of closure.cannotLink[i]) if (partner(j) === h) broken++
        const d = dist2[i * k + h]
        const cost = options.rule === 'pck' ? 0.5 * d + options.weight * broken : broken > 0 ? Infinity : d
        if (cost < bestCost) {
          best = h
          bestCost = cost
        }
      }
      if (best < 0) {
        failed = true
        labels[i] = -1
      } else labels[i] = best
    }
    return { labels, failed }
  }
  const update = (centroids: readonly (readonly number[])[], labels: Int32Array): number[][] =>
    centroids.map((c, h) => {
      const members = Array.from(labels.keys()).filter((i) => labels[i] === h)
      return members.length > 0 ? toFlat(mean(take(rows as number[][], members, 0), 0)) : [...c]
    })
  let centroids = start.map((c) => [...c])
  let { labels, failed } = assign(centroids, null)
  const out: ConstrainedKMeansState[] = [{ t: 0, centroids, labels, failed, converged: failed }]
  for (let t = 1; t <= maxSteps && !out[out.length - 1].converged; t++) {
    const previous = labels
    centroids = update(centroids, previous)
    ;({ labels, failed } = assign(centroids, previous))
    const same = labels.every((l, i) => l === previous[i])
    out.push({ t, centroids, labels, failed, converged: failed || same })
  }
  return out
}

/** The metric relevant component analysis learns: the whitening W = C^(−1/2) and the whitened rows. */
export interface RelevantComponents {
  readonly covariance: number[][]
  readonly whitening: number[][]
  readonly transformed: number[][]
}

/**
 * Relevant component analysis: the within-chunklet covariance C of the groups of two or more points (each point
 * centred on its chunklet's mean, averaged over the points in chunklets) and the whitening x ↦ C^(−1/2) x, from the
 * engine's eigendecomposition with the eigenvalues floored at `ridge` times the largest. Null when no group has two
 * points.
 */
export function relevantComponentMetric(
  rows: readonly (readonly number[])[],
  groups: readonly (readonly number[])[],
  ridge = 1e-6,
): RelevantComponents | null {
  const chunklets = groups.filter((g) => g.length > 1)
  if (chunklets.length === 0) return null
  const centred = chunklets.flatMap((g) => {
    const block = take(rows as number[][], [...g], 0)
    const mu = toFlat(mean(block, 0))
    return (toArray(block) as number[][]).map((r) => r.map((v, j) => v - mu[j]))
  })
  const p = centred.length
  const C = (toArray(matmul(transpose(centred), centred)) as number[][]).map((r) => r.map((v) => v / p))
  const { eigenvalues, eigenvectors } = eigh(C)
  const values = toFlat(eigenvalues)
  const top = Math.max(...values)
  if (!(top > 0)) return null
  const V = toArray(eigenvectors) as number[][]
  const scale = values.map((v) => 1 / Math.sqrt(Math.max(v, ridge * top)))
  // W = V diag(1 / √λ) Vᵀ.
  const W = toArray(
    matmul(
      V.map((r) => r.map((v, j) => v * scale[j])),
      transpose(V),
    ),
  ) as number[][]
  const transformed = toArray(matmul(rows as number[][], transpose(W) as Value)) as number[][]
  return { covariance: C, whitening: W, transformed }
}
