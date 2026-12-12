/**
 * A label tree for extreme multilabel classification, composed from omai-engine's `kMeans`. It stands in for a missing
 * engine `labelTree` (sketched in OMAI_ENGINE_GAPS.md). The labels are split recursively into two halves of equal
 * size, Parabel-style: a 2-means fit on the label vectors gives two centres, and the labels are sorted by how much
 * nearer they are to the first centre and cut at the median. A query descends the tree by beam search and only the
 * labels in the leaves it reaches are scored.
 */
import { kMeans } from 'omai-engine/cluster'
import { keyFromPath } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'

/** One node of a label tree: its unit centre, its children (internal) or its labels (leaf), and its depth. */
export interface LabelNode {
  readonly centre: number[]
  readonly children: readonly [number, number] | null
  readonly labels: number[]
  readonly depth: number
}

const dot = (a: readonly number[], b: readonly number[]) => {
  let s = 0
  for (let i = 0; i < a.length; i++) s += a[i] * b[i]
  return s
}

/** The mean of some rows, scaled to unit length. */
export function unitMean(rows: readonly (readonly number[])[]): number[] {
  const d = rows[0]?.length ?? 0
  const m = new Array<number>(d).fill(0)
  for (const r of rows) for (let i = 0; i < d; i++) m[i] += r[i]
  const norm = Math.sqrt(dot(m, m)) || 1
  return m.map((v) => v / norm)
}

/**
 * Build a balanced binary label tree over label vectors `[L][d]`: nodes split in two equal halves until a leaf holds
 * at most `leafSize` labels. Returns the nodes, the root first.
 */
export function labelTree(vectors: readonly (readonly number[])[], leafSize: number, seed: number): LabelNode[] {
  const nodes: LabelNode[] = []
  const build = (labels: number[], depth: number): number => {
    const id = nodes.length
    const centre = unitMean(labels.map((l) => vectors[l]))
    nodes.push({ centre, children: null, labels, depth })
    if (labels.length <= leafSize) return id
    const rows = labels.map((l) => [...vectors[l]])
    const fit = kMeans.with({ nClusters: 2, maxIter: 50 }).fit({ x: rows }, { key: keyFromPath(seed, id) })
    const dist = toArray(fit.transform(rows)) as number[][]
    const order = labels.map((l, i) => ({ l, gap: dist[i][0] - dist[i][1] })).sort((a, b) => a.gap - b.gap)
    const half = Math.ceil(order.length / 2)
    const left = build(
      order.slice(0, half).map((o) => o.l),
      depth + 1,
    )
    const right = build(
      order.slice(half).map((o) => o.l),
      depth + 1,
    )
    nodes[id] = { centre, children: [left, right], labels, depth }
    return id
  }
  build(
    Array.from({ length: vectors.length }, (_, l) => l),
    0,
  )
  return nodes
}

/** The result of one beam search: the top labels, and how many node and label scores it computed. */
export interface BeamResult {
  readonly top: number[]
  readonly scored: number
  readonly leaves: number[]
}

/**
 * Beam search down a label tree: from the root, expand every internal node of the beam, score its children by the inner
 * product of their centres with the query, and keep the `beam` best nodes; when the beam holds only leaves, score
 * their labels against the query with `labelVectors` and return the `k` best.
 */
export function beamSearch(
  nodes: readonly LabelNode[],
  labelVectors: readonly (readonly number[])[],
  query: readonly number[],
  beam: number,
  k: number,
): BeamResult {
  let frontier: { id: number; score: number }[] = [{ id: 0, score: 0 }]
  let scored = 0
  while (frontier.some((f) => nodes[f.id].children !== null)) {
    const next: { id: number; score: number }[] = []
    for (const f of frontier) {
      const ch = nodes[f.id].children
      if (ch === null) next.push(f)
      else
        for (const c of ch) {
          next.push({ id: c, score: dot(query, nodes[c].centre) })
          scored++
        }
    }
    frontier = next.sort((a, b) => b.score - a.score).slice(0, beam)
  }
  const candidates = frontier.flatMap((f) => nodes[f.id].labels)
  scored += candidates.length
  const top = candidates
    .map((l) => ({ l, s: dot(query, labelVectors[l]) }))
    .sort((a, b) => b.s - a.s)
    .slice(0, k)
    .map((c) => c.l)
  return { top, scored, leaves: frontier.map((f) => f.id) }
}

/** The `k` labels with the largest inner product with the query, scoring every label (one-versus-rest). */
export function exhaustiveTop(
  labelVectors: readonly (readonly number[])[],
  query: readonly number[],
  k: number,
): number[] {
  return labelVectors
    .map((v, l) => ({ l, s: dot(query, v) }))
    .sort((a, b) => b.s - a.s)
    .slice(0, k)
    .map((c) => c.l)
}
