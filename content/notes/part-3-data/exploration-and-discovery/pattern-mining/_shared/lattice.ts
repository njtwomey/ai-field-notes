/**
 * The itemset lattice of the note's worked example, coloured by what Apriori does to each itemset level by level. The
 * mining is omai-engine's traced `aprioriAlgorithm`; this module only replays its levels as join, prune and count
 * frames for the walk-through, classifying each itemset from the frequent itemsets the engine found.
 */
import { aprioriAlgorithm, type FrequentItemset } from 'omai-engine/patterns'
import { iterate } from 'omai-engine/trace'

/** The worked example's items and the initials the lattice labels them by. */
export const WORKED_ITEMS = ['bread', 'milk', 'eggs', 'jam', 'cola'] as const
export const WORKED_INITIALS = ['B', 'M', 'E', 'J', 'C'] as const

/** The ten baskets of the worked example, as item ids. */
export const WORKED_BASKETS: readonly (readonly number[])[] = [
  [0, 1, 2],
  [0, 1, 2],
  [0, 1, 2, 3],
  [0, 3],
  [0, 3, 4],
  [1, 2],
  [2, 4],
  [0, 1],
  [0, 2],
  [1, 3],
]

/** What Apriori has done to an itemset so far. */
export type NodeStatus = 'unseen' | 'candidate' | 'pruned' | 'frequent' | 'infrequent'

/** One itemset of the lattice and where it is drawn. */
export interface LatticeNode {
  readonly items: readonly number[]
  readonly label: string
  readonly x: number
  readonly y: number
}

/** One frame of the walk-through. */
export interface LatticeFrame {
  /** The level (itemset size) the frame is at; 0 before the first. */
  readonly k: number
  readonly phase: 'start' | 'join' | 'prune' | 'count' | 'stop'
  /** A status per node, in node order. */
  readonly status: readonly NodeStatus[]
  /** Candidates at this level: joined, removed by the prune, counted against the baskets, found frequent. */
  readonly joined: number
  readonly pruned: number
  readonly counted: number
  readonly frequent: number
  /** Itemsets counted against the baskets so far, all levels. */
  readonly countedTotal: number
}

const keyOf = (items: readonly number[]) => items.join(',')

/**
 * Every non-empty itemset of `m` items, by size and then lexicographically, laid out one row per size (size 1 at the
 * top) and centred in each row.
 *
 * @param m - The number of items.
 * @param initials - A short label per item.
 * @returns The nodes.
 */
export function latticeNodes(m: number, initials: readonly string[]): LatticeNode[] {
  const bySize: number[][][] = Array.from({ length: m + 1 }, () => [])
  for (let mask = 1; mask < 1 << m; mask++) {
    const items: number[] = []
    for (let i = 0; i < m; i++) if (mask & (1 << i)) items.push(i)
    bySize[items.length].push(items)
  }
  const nodes: LatticeNode[] = []
  for (let k = 1; k <= m; k++) {
    const row = bySize[k].sort((a, b) => {
      for (let i = 0; i < k; i++) if (a[i] !== b[i]) return a[i] - b[i]
      return 0
    })
    row.forEach((items, j) =>
      nodes.push({ items, label: items.map((i) => initials[i]).join(''), x: j - (row.length - 1) / 2, y: m + 1 - k }),
    )
  }
  return nodes
}

/**
 * The edges of the lattice's Hasse diagram (each itemset to the supersets one item larger), as one polyline with NaN
 * breaks.
 *
 * @param nodes - The nodes from {@link latticeNodes}.
 * @returns The x and y of the polyline.
 */
export function latticeEdges(nodes: readonly LatticeNode[]): { x: number[]; y: number[] } {
  const at = new Map(nodes.map((n) => [keyOf(n.items), n]))
  const x: number[] = []
  const y: number[] = []
  for (const n of nodes) {
    if (n.items.length < 2) continue
    for (let drop = 0; drop < n.items.length; drop++) {
      const sub = at.get(keyOf(n.items.filter((_, i) => i !== drop)))
      if (!sub) continue
      x.push(sub.x, n.x, NaN)
      y.push(sub.y, n.y, NaN)
    }
  }
  return { x, y }
}

/**
 * Apriori's walk-through on the lattice: the engine's traced run gives the frequent itemsets of each level, and each
 * level becomes a join frame (the candidates from pairs of frequent itemsets sharing all but their last item), a prune
 * frame (candidates with an infrequent subset removed), and a count frame (the rest counted, frequent or not).
 *
 * @param baskets - The baskets.
 * @param m - The number of items.
 * @param minSupport - The support threshold as a fraction of the baskets.
 * @param nodes - The nodes from {@link latticeNodes}.
 * @returns The frames, opening on the empty lattice.
 */
export function aprioriFrames(
  baskets: readonly (readonly number[])[],
  m: number,
  minSupport: number,
  nodes: readonly LatticeNode[],
): LatticeFrame[] {
  const states = Array.from(iterate(aprioriAlgorithm(baskets, { minSupport }), { maxSteps: m + 2 }), (s) => s.state)
  const status: NodeStatus[] = nodes.map(() => 'unseen')
  const frames: LatticeFrame[] = [
    { k: 0, phase: 'start', status: [...status], joined: 0, pruned: 0, counted: 0, frequent: 0, countedTotal: 0 },
  ]
  let countedTotal = 0
  let previous = new Set<string>()
  for (const state of states) {
    const k = state.k
    if (k < 1 || k > m) continue
    const level: readonly FrequentItemset[] = state.level
    const frequent = new Set(level.map((s) => keyOf(s.items)))
    const joined: number[] = []
    const pruned: number[] = []
    nodes.forEach((n, i) => {
      if (n.items.length !== k) return
      if (k === 1) {
        joined.push(i)
        return
      }
      const without = (drop: number) => keyOf(n.items.filter((_, j) => j !== drop))
      if (!previous.has(without(k - 1)) || !previous.has(without(k - 2))) return
      joined.push(i)
      for (let drop = 0; drop < k; drop++) if (!previous.has(without(drop))) return void pruned.push(i)
    })
    if (joined.length === 0) break
    const base = { k, joined: joined.length, pruned: pruned.length, counted: 0, frequent: 0, countedTotal }
    for (const i of joined) status[i] = 'candidate'
    frames.push({ ...base, phase: 'join', status: [...status] })
    if (k > 1) {
      for (const i of pruned) status[i] = 'pruned'
      frames.push({ ...base, phase: 'prune', status: [...status] })
    }
    const counted = joined.filter((i) => status[i] === 'candidate')
    for (const i of counted) status[i] = frequent.has(keyOf(nodes[i].items)) ? 'frequent' : 'infrequent'
    countedTotal += counted.length
    frames.push({
      ...base,
      phase: 'count',
      status: [...status],
      counted: counted.length,
      frequent: level.length,
      countedTotal,
    })
    previous = frequent
    if (state.done) break
  }
  const last = frames[frames.length - 1]
  frames.push({ ...last, phase: 'stop', k: last.k + 1, joined: 0, pruned: 0, counted: 0, frequent: 0 })
  return frames
}
