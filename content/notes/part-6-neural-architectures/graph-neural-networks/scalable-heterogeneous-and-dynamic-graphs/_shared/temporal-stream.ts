/**
 * A temporal graph network's memory over a stream of timed interactions, and how far information from one node can
 * travel through the stream. Composed from engine calls (`graph` and `connectedComponents` for the static view); the
 * memory updater is the caller's (the worked example's average, or an engine GRU cell). The engine has no temporal
 * graph module yet (gap GR-1).
 */
import { connectedComponents, graph } from 'omai-engine/graph'

/** One interaction: two node indices, a time and an edge feature vector. */
export type TimedEvent = {
  readonly source: number
  readonly destination: number
  readonly time: number
  readonly feature: readonly number[]
}

/** A memory updater: a node's new memory from its own, the other endpoint's, the event feature and the time since its last update. */
export type MemoryUpdate = (
  self: readonly number[],
  other: readonly number[],
  feature: readonly number[],
  dt: number,
) => number[]

/** The memories after each prefix of the stream. */
export type MemoryTrace = {
  /** `memory[k][i]`: node i's memory after the first k events (one more entry than events). */
  memory: number[][][]
  /** `lastUpdate[k][i]`: the time of node i's last update after the first k events. */
  lastUpdate: number[][]
  /** `gaps[k]`: the times since the last update of the source and destination of event k. */
  gaps: [number, number][]
}

/**
 * Replay the events in order: each updates the memories of its two endpoints from their memories just before it
 * (TGN's memory module). Memories start at zero, last updates at time 0.
 */
export function memoryTrace(
  nodes: number,
  dim: number,
  events: readonly TimedEvent[],
  update: MemoryUpdate,
): MemoryTrace {
  let memory = Array.from({ length: nodes }, () => new Array<number>(dim).fill(0))
  let last = new Array<number>(nodes).fill(0)
  const trace: MemoryTrace = { memory: [memory], lastUpdate: [last], gaps: [] }
  for (const e of events) {
    const { source: u, destination: v, time } = e
    const dtU = time - last[u]
    const dtV = time - last[v]
    const next = memory.slice()
    next[u] = update(memory[u], memory[v], e.feature, dtU)
    next[v] = update(memory[v], memory[u], e.feature, dtV)
    const nextLast = last.slice()
    nextLast[u] = time
    nextLast[v] = time
    memory = next
    last = nextLast
    trace.memory.push(memory)
    trace.lastUpdate.push(last)
    trace.gaps.push([dtU, dtV])
  }
  return trace
}

/**
 * The nodes that information from `origin` can have reached after each prefix of the stream: an event passes it on
 * when either endpoint already holds it, so it travels only along paths with increasing event times.
 */
export function timeRespectingReach(nodes: number, events: readonly TimedEvent[], origin: number): boolean[][] {
  let held = new Array<boolean>(nodes).fill(false)
  held[origin] = true
  const out = [held]
  for (const e of events) {
    held = held.slice()
    if (held[e.source] || held[e.destination]) held[e.source] = held[e.destination] = true
    out.push(held)
  }
  return out
}

/** The nodes joined to `origin` by any path of the events so far, in any time order: its connected component. */
export function staticReach(nodes: number, events: readonly TimedEvent[], origin: number): boolean[][] {
  return Array.from({ length: events.length + 1 }, (_, k) => {
    const labels = connectedComponents(
      graph(
        events.slice(0, k).map((e) => [e.source, e.destination] as const),
        { nodes },
      ),
    ).labels
    return Array.from(labels, (c) => c === labels[origin])
  })
}
