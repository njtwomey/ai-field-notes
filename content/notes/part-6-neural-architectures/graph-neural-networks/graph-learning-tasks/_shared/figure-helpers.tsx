/**
 * Figure plumbing shared by the graph-learning-tasks notes: a training run sliced between frames, and the layers that
 * draw a small graph.
 */
import { useEffect, useState } from 'react'
import { type Layer, lines, points, type PointSet } from 'omai-render/charts'
import { type PlaybackController, usePlayback } from 'omai-render/react'
import type { Tokens } from 'omai-render/theme'
import { colouredNodes, edgeCurve, slotColour } from '../../_shared/graph-drawing'

/** Milliseconds of work per slice, so the page stays responsive while a run fills in. */
const SLICE = 25
/** Checkpoints per slice at most, so a slice ends even where the clock does not advance during a task. */
const MAX_PER_SLICE = 50

/**
 * Runs a generator of checkpoints in short slices between frames and returns the checkpoints so far, keyed to the
 * setup that started it: a new setup restarts the run. A generator that throws ends the run with its error.
 */
export function useSlicedRun<S, C>(setup: S, run: (setup: S) => Generator<C>) {
  const [state, setState] = useState<{ setup: S; checkpoints: C[]; done: boolean; error: string | null }>({
    setup,
    checkpoints: [],
    done: false,
    error: null,
  })
  useEffect(() => {
    const it = run(setup)
    const checkpoints: C[] = []
    let timer = 0
    const slice = () => {
      const start = performance.now()
      let done = false
      let error: string | null = null
      try {
        for (let k = 0; k < MAX_PER_SLICE && performance.now() - start < SLICE; k++) {
          const next = it.next()
          if (next.done) {
            done = true
            break
          }
          checkpoints.push(next.value)
        }
      } catch (e) {
        console.error(e)
        error = e instanceof Error ? e.message : String(e)
        done = true
      }
      setState({ setup, checkpoints: [...checkpoints], done, error })
      if (!done) timer = window.setTimeout(slice, 0)
    }
    timer = window.setTimeout(slice, 0)
    return () => window.clearTimeout(timer)
  }, [setup, run])
  return state.setup === setup ? state : { setup, checkpoints: [] as C[], done: false, error: null }
}

/** A player over a run's checkpoints so far (60 frames a second), back at the first whenever the setup changes. */
export function useRunPlayback<S>(setup: S, count: number): PlaybackController {
  const pb = usePlayback(Math.max(1, count), { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [setup, pause, seek])
  return pb
}

/**
 * The value as it was once it stopped changing for `ms` milliseconds: a study over a slider's value runs once the
 * slider rests, not on every frame of a drag. Memoise the object passed in, or it never settles.
 */
export function useSettled<T>(value: T, ms = 200): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = window.setTimeout(() => setSettled(value), ms)
    return () => window.clearTimeout(id)
  }, [value, ms])
  return settled
}

/** A drawn graph: node positions and undirected edges as index pairs. */
export type Drawing = { pos: readonly (readonly [number, number])[]; edges: readonly (readonly [number, number])[] }

/** Positions of n nodes evenly on a circle of the given radius about (cx, cy), node 0 at the top. */
export function circleLayout(n: number, cx = 0, cy = 0, radius = 1): [number, number][] {
  return Array.from({ length: n }, (_, i) => {
    const a = Math.PI / 2 - (2 * Math.PI * i) / n
    return [cx + radius * Math.cos(a), cy + radius * Math.sin(a)] as [number, number]
  })
}

/** Options of {@link graphLayers}. */
export type GraphLayerOptions = {
  /** A class per node (palette slot k for class k); absent, nodes are muted. */
  classes?: ArrayLike<number>
  classNames?: readonly string[]
  /** A colour per node (e.g. from the site's diverging ramp), in place of classes. */
  colors?: readonly string[]
  /** Text beside each node. */
  labels?: readonly (string | null)[]
  /** Nodes ringed in ink. */
  marked?: readonly number[]
  /** Edges drawn dashed and muted (indices into `edges`). */
  faded?: ReadonlySet<number>
  /** Node marker size in pixels (default 14). */
  size?: number
  /** Edge width in pixels (default 1.5). */
  edgeWidth?: number
}

/** The layers that draw a graph in a chart: edges, then any marked rings, then the nodes. */
export function graphLayers(d: Drawing, t: Tokens, o: GraphLayerOptions = {}): Layer[] {
  const solid = d.edges.filter((_, k) => !o.faded?.has(k))
  const faded = d.edges.filter((_, k) => o.faded?.has(k) === true)
  const size = o.size ?? 14
  const layers: Layer[] = []
  if (solid.length > 0)
    layers.push(lines([{ name: 'edges', ...edgeCurve(d.pos, solid), colour: t.muted, width: o.edgeWidth ?? 1.5 }]))
  if (faded.length > 0)
    layers.push(
      lines([{ name: 'removed edges', ...edgeCurve(d.pos, faded), colour: t.muted, width: 1, dash: 'dashed' }]),
    )
  const sets: PointSet[] = []
  if (o.marked && o.marked.length > 0)
    sets.push({
      name: 'marked',
      x: o.marked.map((v) => d.pos[v][0]),
      y: o.marked.map((v) => d.pos[v][1]),
      colour: t.fg,
      size: size + 9,
    })
  const labelsOf = (nodes: readonly number[]) =>
    o.labels ? { labels: nodes.map((v) => o.labels?.[v] ?? ''), labelColour: t.fg } : {}
  const all = d.pos.map((_, v) => v)
  if (o.colors) {
    sets.push(
      ...colouredNodes(d.pos, o.colors, {
        name: 'nodes',
        size,
        ...(o.labels ? { labels: all.map((v) => o.labels?.[v] ?? ''), labelColour: t.fg } : {}),
      }),
    )
  } else if (o.classes) {
    const classes = o.classes
    const ids = [...new Set(Array.from(classes))].sort((a, b) => a - b)
    for (const c of ids) {
      const nodes = all.filter((v) => classes[v] === c)
      sets.push({
        name: o.classNames?.[c] ?? `class ${c}`,
        x: nodes.map((v) => d.pos[v][0]),
        y: nodes.map((v) => d.pos[v][1]),
        colour: slotColour(t, c),
        size,
        ...labelsOf(nodes),
      })
    }
  } else {
    sets.push({
      name: 'nodes',
      x: all.map((v) => d.pos[v][0]),
      y: all.map((v) => d.pos[v][1]),
      colour: t.muted,
      size,
      ...labelsOf(all),
    })
  }
  const shown = sets.filter((s) => (s.x as number[]).length > 0)
  if (shown.length > 0) layers.push(points(shown))
  return layers
}

/** The axis ranges that fit a drawing, padded on every side. */
export function drawingRange(ds: readonly Drawing[], pad = 0.4): { x: [number, number]; y: [number, number] } {
  const xs = ds.flatMap((d) => d.pos.map((p) => p[0]))
  const ys = ds.flatMap((d) => d.pos.map((p) => p[1]))
  return {
    x: [Math.min(...xs) - pad, Math.max(...xs) + pad],
    y: [Math.min(...ys) - pad, Math.max(...ys) + pad],
  }
}
