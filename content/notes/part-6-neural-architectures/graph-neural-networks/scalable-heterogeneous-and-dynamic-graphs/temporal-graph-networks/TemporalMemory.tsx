import { useCallback, useMemo } from 'react'
import { lines, points, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { GRUCell } from 'omai-engine/nn'
import { keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { bareChart, colouredNodes, divergingColour, segmentsCurve } from '../../_shared/graph-drawing'
import { memoryTrace, staticReach, timeRespectingReach, type MemoryUpdate } from '../_shared/temporal-stream'
import { averageUpdate, EVENTS, NAMES, NODES, POSITIONS, USERS } from './events'

type Updater = 'average' | 'gru'
const UPDATERS: { value: Updater; label: string }[] = [
  { value: 'average', label: 'average (worked example)' },
  { value: 'gru', label: 'GRU cell, random weights' },
]
const ORIGINS = NAMES.map((n) => ({ value: n, label: n }))
const RANGE = { x: [-0.8, 3.8] as [number, number], y: [-0.6, 4.6] as [number, number] }
const SYMBOLS = POSITIONS.map((_, i) => (i < USERS ? 'circle' : 'rect'))
const stamp = (s: number) => (s === 0 ? 'start' : `event ${s} at t = ${EVENTS[s - 1]?.time ?? ''}`)

/**
 * A temporal graph network's memory module on ten timed interactions (`memoryTrace`), stepped one event at a time,
 * with the nodes that one node's information can have reached along time-respecting paths (`timeRespectingReach`)
 * against those joined to it by any path (`staticReach`).
 */
export function TemporalMemory() {
  const { values: state, set } = useParams({ updater: 'average' as Updater, origin: 'u1' as string, seed: 3 })
  const t = useTokens()
  const pb = usePlayback(EVENTS.length + 1, { fps: 60 })
  const step = Math.min(pb.frame, EVENTS.length)

  const update = useMemo((): MemoryUpdate => {
    if (state.updater === 'average') return averageUpdate
    const cell = new GRUCell(3, 1, { key: keyFromPath(0, 'temporal-memory/gru', state.seed) })
    // Input: the other endpoint's memory, the rating and a one-frequency time encoding cos(0.3 Δt).
    return (self, other, x, dt) => toFlat(cell.forward({ input: [other[0], x[0], Math.cos(0.3 * dt)], h: [...self] }))
  }, [state.updater, state.seed])
  const trace = useMemo(() => memoryTrace(NODES, 1, EVENTS, update), [update])
  const origin = NAMES.indexOf(state.origin)
  const reach = useMemo(() => timeRespectingReach(NODES, EVENTS, origin), [origin])
  const connected = useMemo(() => staticReach(NODES, EVENTS, origin), [origin])
  const memory = useMemo(() => trace.memory[step].map((m) => m[0]), [trace, step])
  const current = step > 0 ? EVENTS[step - 1] : null

  const build = useCallback(
    (fig: Figure) => {
      const bound = Math.max(1e-9, ...trace.memory.flatMap((ms) => ms.map((m) => Math.abs(m[0]))))
      const colours = memory.map((m) => divergingColour(t.mode, (m / bound + 1) / 2))
      const past = EVENTS.slice(0, Math.max(0, step - 1))
      const held = POSITIONS.filter((_, i) => reach[step][i])
      const linked = POSITIONS.filter((_, i) => connected[step][i] && !reach[step][i])
      const rings: PointSet[] = [
        ...(linked.length > 0
          ? [
              {
                name: 'joined in the wrong order',
                x: linked.map((p) => p[0]),
                y: linked.map((p) => p[1]),
                colour: t.muted,
                size: 34,
              },
            ]
          : []),
        ...(held.length > 0
          ? [
              {
                name: `reached from ${state.origin}`,
                x: held.map((p) => p[0]),
                y: held.map((p) => p[1]),
                colour: t.fg,
                size: 36,
              },
            ]
          : []),
      ]
      return bareChart(
        fig,
        [
          lines([
            ...(past.length > 0
              ? [
                  {
                    name: 'past events',
                    ...segmentsCurve(past.map((e) => ({ from: POSITIONS[e.source], to: POSITIONS[e.destination] }))),
                    colour: t.muted,
                    width: 1,
                  },
                ]
              : []),
            ...(current
              ? [
                  {
                    name: 'current event',
                    ...segmentsCurve([{ from: POSITIONS[current.source], to: POSITIONS[current.destination] }]),
                    colour: t.fg,
                    width: 3,
                  },
                ]
              : []),
          ]),
          points([
            ...rings,
            ...colouredNodes(POSITIONS, colours, {
              name: 'memory',
              size: 26,
              symbol: SYMBOLS,
              labels: memory.map((m, i) => `${NAMES[i]}: ${formatNumber(Number(m.toFixed(3)))}`),
              labelColour: t.fg,
            }),
          ]),
        ],
        RANGE,
      )
    },
    [trace, memory, step, reach, connected, current, state.origin, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Node memories over an event stream"
      playback={pb}
      controls={
        <>
          <Select
            label="memory updater"
            value={state.updater}
            options={UPDATERS}
            onChange={(u) => set({ updater: u })}
          />
          <Select
            label="follow information from"
            value={state.origin}
            options={ORIGINS}
            onChange={(o) => set({ origin: o })}
          />
          {state.updater === 'gru' && (
            <NumberField
              label="GRU seed"
              value={state.seed}
              onChange={(s) => set({ seed: s })}
              min={0}
              max={999}
              step={1}
              integer
            />
          )}
          <div className="w-full">
            <Player controller={pb} stamp={stamp} />
          </div>
        </>
      }
      caption={`Ten timed ratings between five users (left) and three items (right); step through them with the player. Each event updates the memories of its two endpoints from their memories just before it: with the average updater, $s \\leftarrow (s + s_{\\text{other}} + \\text{rating})/2$, the worked example's rule; with the GRU updater, a GRU cell with random weights reads the other memory, the rating and a time encoding $\\cos(0.3\\,\\Delta t)$. Node colour and label show the memory. The ink ring marks the nodes that information from the chosen node can have reached along paths whose event times increase; the grey ring marks nodes joined to it by earlier events in the wrong order, which a static graph of the same edges would count as reachable. Past events are drawn thin and the current one thick.`}
      readouts={[
        {
          label: 'current event',
          value: current
            ? `${NAMES[current.source]} rates ${NAMES[current.destination]} ${current.feature[0]} at t = ${current.time}`
            : '·',
        },
        {
          label: 'time since last update (user, item)',
          value: current ? trace.gaps[step - 1].map((g) => formatNumber(g)).join(', ') : '·',
        },
        {
          label: `reached from ${state.origin}: time-respecting / any order`,
          value: `${reach[step].filter(Boolean).length} / ${connected[step].filter(Boolean).length}`,
        },
      ]}
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart aspect={576 / 320} build={build} />
      </div>
    </FigureFrame>
  )
}
