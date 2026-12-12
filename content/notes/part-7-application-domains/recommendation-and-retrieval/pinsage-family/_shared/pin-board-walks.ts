/**
 * Random walks on a toy pin–board graph, for the PinSage neighbourhood figure. The graph is omai-engine/graph's
 * `graph` and the walks are its uniform `randomWalks`: on the bipartite graph a uniform step from a pin goes to a random
 * board of that pin, and the next step to a random pin of that board, so one pin → board → pin hop is two graph steps.
 */
import { graph, randomWalks } from 'omai-engine/graph'
import { keyFromPath } from 'omai-engine/random'

/** Each board lists the pins saved to it (pins numbered from 1). Pin 1 is the query. */
export const BOARDS: number[][] = [
  [1, 2, 3, 4],
  [1, 3, 5],
  [4, 6, 7],
  [5, 8, 9],
  [2, 6],
]
export const PINS = 9
export const QUERY = 1

/** Node labels: pins p1..p9 are nodes 0..8, boards b1..b5 are nodes 9..13. */
const LABELS = [...Array.from({ length: PINS }, (_, i) => `p${i + 1}`), ...BOARDS.map((_, b) => `b${b + 1}`)]
const PIN_BOARD = graph(
  BOARDS.flatMap((pins, b) => pins.map((p) => [`p${p}`, `b${b + 1}`] as const)),
  { nodes: LABELS },
)

/** One walk as the pins it visits (starting with the query) and the boards (0-based) it passes through. */
export interface PinBoardWalk {
  pins: number[]
  boards: number[]
}

/**
 * `count` walks of `hops` pin → board → pin hops from the query pin. The walks for one hop count share a key, so
 * the first n walks stay the same as more are added.
 */
export function pinBoardWalks(hops: number, count: number, seed = 0): PinBoardWalk[] {
  const walks = randomWalks(PIN_BOARD, [`p${QUERY}`], 2 * hops, keyFromPath(seed, 11, hops), { walksPerNode: count })
  return walks.map((nodes) => ({
    pins: nodes.filter((_, s) => s % 2 === 0).map((v) => v + 1),
    boards: nodes.filter((_, s) => s % 2 === 1).map((v) => v - PINS),
  }))
}

/** Visits to each pin (index = pin number) over the first n walks, the query's start not counted. */
export function visitCounts(walks: readonly PinBoardWalk[], n: number): number[] {
  const c = new Array<number>(PINS + 1).fill(0)
  for (const w of walks.slice(0, n)) for (const p of w.pins.slice(1)) c[p] = (c[p] ?? 0) + 1
  return c
}
