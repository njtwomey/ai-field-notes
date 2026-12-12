/**
 * Huffman's construction step by step, read from the states of omai-engine's `huffmanAlgorithm` (stepped with
 * `iterate`): at each step the forest's nodes with their parents and digits, the queue in pop order, the nodes the
 * step popped and created, where the new node went, the equal-weight roots the tie rule left in the queue, the symbols
 * under each popped node and every symbol's partial codeword. Presentation only: the merges are the engine's.
 */
import { huffmanAlgorithm, type HuffmanState } from 'omai-engine/information'
import { iterate } from 'omai-engine/trace'
import { popOrder } from './forest'

export interface StepNode {
  readonly id: number
  readonly weight: number
  readonly children: readonly number[]
  /** The leaf's symbol (undefined for merged nodes and padding leaves). */
  readonly symbol?: number
  /** A zero-weight padding leaf of a D-ary code. */
  readonly dummy: boolean
  readonly parent: number | null
  /** The digit on the edge from the parent (null for a root). */
  readonly digit: number | null
}

export interface HuffmanStep {
  readonly t: number
  readonly arity: number
  readonly symbols: number
  readonly nodes: readonly StepNode[]
  /** The roots still to merge, in pop order (least weight first, ties by creation order). */
  readonly queue: readonly number[]
  readonly popped: readonly number[]
  /** The node this step created (−1 at step 0). */
  readonly created: number
  /** Its place in the queue after the step (−1 at step 0). */
  readonly inserted: number
  /** For each popped node, the symbols under it. */
  readonly under: readonly (readonly number[])[]
  /** Roots left in the queue with the same weight as the last one popped (the tie rule chose against them). */
  readonly tied: readonly number[]
  /** Each symbol's codeword so far, read from its current root down ('' while it is a root itself). */
  readonly codewords: readonly string[]
  readonly done: boolean
}

const EPS = 1e-12

function stepOf(
  state: HuffmanState,
  t: number,
  arity: number,
  symbols: number,
  previous: HuffmanStep | null,
): HuffmanStep {
  const parent = new Map<number, { parent: number; digit: number }>()
  for (const n of state.nodes) n.children.forEach((c, d) => parent.set(c, { parent: n.id, digit: d }))
  const nodes: StepNode[] = state.nodes.map((n) => ({
    id: n.id,
    weight: n.weight,
    children: n.children,
    ...(n.symbol === undefined ? {} : { symbol: n.symbol }),
    dummy: n.children.length === 0 && n.symbol === undefined,
    parent: parent.get(n.id)?.parent ?? null,
    digit: parent.get(n.id)?.digit ?? null,
  }))
  const queue = popOrder(state).queue
  const leafOf = new Map<number, number>()
  nodes.forEach((n) => {
    if (n.symbol !== undefined) leafOf.set(n.symbol, n.id)
  })
  const codewords = Array.from({ length: symbols }, (_, k) => {
    const digits: number[] = []
    for (let v = leafOf.get(k); v !== undefined;) {
      const p = parent.get(v)
      if (!p) break
      digits.push(p.digit)
      v = p.parent
    }
    return digits
      .reverse()
      .map((d) => d.toString(36))
      .join('')
  })
  const symbolsUnder = (v: number): number[] => {
    const n = nodes[v]
    if (!n) return []
    if (n.children.length === 0) return n.symbol === undefined ? [] : [n.symbol]
    return n.children.flatMap(symbolsUnder)
  }
  const popped = state.last?.children ?? []
  const created = state.last?.node ?? -1
  const lastWeight = nodes[popped[popped.length - 1] ?? -1]?.weight
  const tied =
    previous && lastWeight !== undefined
      ? previous.queue.filter((v) => !popped.includes(v) && Math.abs((nodes[v]?.weight ?? -1) - lastWeight) < EPS)
      : []
  return {
    t,
    arity,
    symbols,
    nodes,
    queue,
    popped: t === 0 ? [] : popped,
    created: t === 0 ? -1 : created,
    inserted: t === 0 ? -1 : queue.indexOf(created),
    under: t === 0 ? [] : popped.map(symbolsUnder),
    tied: t === 0 ? [] : tied,
    codewords,
    done: queue.length <= 1,
  }
}

/** Every step of Huffman's algorithm on these probabilities, step 0 (the leaves) first. */
export function huffmanSteps(p: readonly number[], arity: number): HuffmanStep[] {
  const out: HuffmanStep[] = []
  for (const { state } of iterate(huffmanAlgorithm([...p], { arity }), { maxSteps: 4 * p.length + 4 })) {
    out.push(stepOf(state, out.length, arity, p.length, out[out.length - 1] ?? null))
  }
  return out
}
