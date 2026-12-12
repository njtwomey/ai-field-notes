/**
 * Walk-throughs and read-outs for the random-walk embedding figures: a fixed drawing of the hubs-and-leaves graph, one
 * node2vec walk with the transition distribution behind every step (omai-engine `node2vecWalks` and
 * `node2vecTransition`), the agreement of nearest neighbours in an embedding with a labelling, and a two-dimensional
 * view of an embedding by principal components (omai-engine `pca`).
 */

import { pca } from 'omai-engine/decomposition'
import { graph, node2vecTransition, node2vecWalks } from 'omai-engine/graph'
import { keyFromPath } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'
import type { Edge } from './graphs'

/**
 * Positions for {@link hubsAndLeaves}: each community's hub at its centre, ring members on a circle of radius 1.2 with
 * the member that meets the bridge facing the other community, leaves outside their ring member at radius 2.1, and the
 * two bridge nodes between the communities.
 */
export function hubsAndLeavesLayout(): [number, number][] {
  const at: [number, number][] = []
  const place = (offset: number, cx: number, facing: number) => {
    at[offset] = [cx, 0]
    const angle = (i: number) => facing + ((i - 4) * Math.PI) / 4
    for (let i = 1; i <= 8; i++) at[offset + i] = [cx + 1.2 * Math.cos(angle(i)), 1.2 * Math.sin(angle(i))]
    for (let j = 0; j < 4; j++) {
      const a = angle(1 + 2 * j)
      at[offset + 9 + j] = [cx + 2.1 * Math.cos(a), 2.1 * Math.sin(a)]
    }
  }
  place(0, -3, 0)
  place(13, 3, Math.PI)
  at[26] = [-0.6, 0]
  at[27] = [0.6, 0]
  return at
}

/** One sampled walk and the distribution each step was drawn from. */
export interface WalkTrace {
  /** The visited nodes, `length + 1` of them, starting at the start node. */
  readonly nodes: number[]
  /** For step k (from `nodes[k]` to `nodes[k + 1]`): the neighbours of `nodes[k]` and their probabilities. */
  readonly steps: { readonly candidates: number[]; readonly probabilities: number[] }[]
}

/**
 * A node2vec walk of `length` steps from `start` with return parameter `p` and in-out parameter `q`, with the
 * transition distribution of every step. The first step has no previous node and is uniform over the neighbours.
 */
export function walkTrace(
  n: number,
  edges: readonly Edge[],
  start: number,
  length: number,
  p: number,
  q: number,
  seed: number,
): WalkTrace {
  const g = graph(
    edges.map(([a, b]) => [a, b]),
    { nodes: n },
  )
  const nodes = node2vecWalks(g, [start], length, keyFromPath(seed, 3), { p, q, walksPerNode: 1 })[0] ?? [start]
  const neighbours = Array.from({ length: n }, () => [] as number[])
  for (const [a, b] of edges) {
    neighbours[a].push(b)
    neighbours[b].push(a)
  }
  const steps = nodes.slice(0, -1).map((node, k) => {
    if (k === 0) {
      const candidates = [...neighbours[node]].sort((a, b) => a - b)
      return { candidates, probabilities: candidates.map(() => 1 / candidates.length) }
    }
    const t = node2vecTransition(g, nodes[k - 1], node, { p, q })
    return { candidates: Array.from(t.nodes), probabilities: Array.from(t.probabilities) }
  })
  return { nodes, steps }
}

/**
 * The share of each node's `k` nearest neighbours (by cosine similarity of the rows of `z`) that carry the node's
 * label, averaged over nodes: 1 when every neighbourhood is pure, about the share of the commonest label at random.
 */
export function neighbourAgreement(z: readonly (readonly number[])[], labels: readonly number[], k: number): number {
  const unit = z.map((r) => {
    const norm = Math.sqrt(r.reduce((s, v) => s + v * v, 0)) || 1
    return r.map((v) => v / norm)
  })
  let agree = 0
  for (let i = 0; i < unit.length; i++) {
    const order = unit
      .map((r, j) => ({ j, s: j === i ? -Infinity : r.reduce((a, v, c) => a + v * unit[i][c], 0) }))
      .sort((a, b) => b.s - a.s)
      .slice(0, k)
    agree += order.filter(({ j }) => labels[j] === labels[i]).length / k
  }
  return agree / unit.length
}

/** The agreement {@link neighbourAgreement} expects from neighbours drawn at random: the chance that another node shares
 * a node's label, averaged over nodes. */
export function chanceAgreement(labels: readonly number[]): number {
  const n = labels.length
  const count = new Map<number, number>()
  for (const l of labels) count.set(l, (count.get(l) ?? 0) + 1)
  return labels.reduce((s, l) => s + ((count.get(l) ?? 1) - 1) / (n - 1), 0) / n
}

/** The first two principal components of the rows of `z` (`[n, 2]`). */
export function principalPlane(z: readonly (readonly number[])[]): number[][] {
  if (z.length < 3 || (z[0]?.length ?? 0) < 2) return z.map((r) => [r[0] ?? 0, r[1] ?? 0])
  const x = z.map((r) => [...r])
  return toArray(pca.with({ nComponents: 2 }).fit({ x }).transform(x)) as number[][]
}
