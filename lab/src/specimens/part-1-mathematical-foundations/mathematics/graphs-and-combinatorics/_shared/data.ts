/** Graph data helpers for the graph specimens. */
import { graph, type Graph } from 'omai-engine/graph'
import { iterate, type Algorithm } from 'omai-engine/trace'

/** A graph over lettered nodes from edges written 'ab' (a → b), with optional weights. */
export function lettered(
  nodes: string,
  edges: readonly (string | readonly [string, number])[],
  directed = true,
): Graph {
  return graph(
    edges.map((e): [string, string] | [string, string, number] =>
      typeof e === 'string' ? [e[0] ?? '', e[1] ?? ''] : [e[0][0] ?? '', e[0][1] ?? '', e[1]],
    ),
    { directed, nodes: nodes.split('') },
  )
}

/** Positions for lettered nodes from a map of letter → [x, y] (grid units, y down). */
export const placed = (nodes: string, at: Record<string, [number, number]>): [number, number][] =>
  nodes.split('').map((c) => at[c] ?? [0, 0])

/** The kept state at player position i (clamped to the last). */
export const stateAt = <S>(frames: readonly S[], i: number): S =>
  frames[Math.max(0, Math.min(i, frames.length - 1))] as S

/**
 * Every state of an algorithm run to its end (at most `maxSteps` steps), each kept through `keep`: the graph
 * algorithms update their arrays in place, so a frame must be copied when it is taken.
 */
export function frames<S, F>(algorithm: Algorithm<S>, maxSteps: number, keep: (s: S, t: number) => F): F[] {
  return Array.from(iterate(algorithm, { maxSteps }), (x) => keep(x.state, x.t))
}

/** The index in `g.edges` of the edge u → v (either way round when undirected), or -1. */
export function edgeIndex(g: Graph): (u: number, v: number) => number {
  const at = new Map(g.edges.map((e, k) => [`${e.source},${e.target}`, k]))
  return (u, v) => at.get(`${u},${v}`) ?? (g.directed ? undefined : at.get(`${v},${u}`)) ?? -1
}

/** Node state from a CLRS colour: white idle, grey active, black done. */
export const colourState = (c: number): 'idle' | 'active' | 'done' => (c === 0 ? 'idle' : c === 1 ? 'active' : 'done')
