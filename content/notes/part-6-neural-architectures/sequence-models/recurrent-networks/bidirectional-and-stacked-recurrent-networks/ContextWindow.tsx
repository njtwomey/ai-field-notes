import { useCallback, useMemo } from 'react'
import { cartesian, points, columns, segments, type Segment } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  type CellKind,
  inputSensitivity,
  randomSequence,
  recurrentParameterCount,
  unrolledGraph,
} from '../_shared/recurrent'

const HIDDEN = 6
const CELLS: { value: CellKind; label: string }[] = [
  { value: 'RNN', label: 'tanh RNN' },
  { value: 'LSTM', label: 'LSTM' },
  { value: 'GRU', label: 'GRU' },
]

/**
 * The unrolled graph of a stacked, optionally bidirectional recurrent network, with the part that the selected output
 * depends on drawn in ink, and the size of that output's derivative with respect to each input.
 */
export function ContextWindow() {
  const t = useTokens()
  const { values, set } = useParams({
    steps: 5,
    layers: 1,
    bidirectional: true as boolean,
    cell: 'LSTM' as CellKind,
    output: 3,
  })
  const { steps, layers, bidirectional, cell } = values
  const s = Math.min(Math.max(1, values.output), steps)

  const graph = useMemo(() => unrolledGraph(steps, layers, bidirectional), [steps, layers, bidirectional])
  const cone = useMemo(() => graph.ancestors(s), [graph, s])
  const inputs = useMemo(() => randomSequence(steps, 7).map((x) => x[0] ?? 0), [steps])
  const sensitivity = useMemo(
    () => inputSensitivity(cell, layers, bidirectional, HIDDEN, inputs, s - 1),
    [cell, layers, bidirectional, inputs, s],
  )
  const parameters = useMemo(
    () => recurrentParameterCount(cell, layers, bidirectional, HIDDEN, 1),
    [cell, layers, bidirectional],
  )

  const buildGraph = useCallback(
    (fig: Figure) => {
      const at = new Map(graph.nodes.map((n) => [n.id, n]))
      const segment = (from: string, to: string): Segment | undefined => {
        const a = at.get(from)
        const b = at.get(to)
        return a && b ? { from: [a.x, a.y], to: [b.x, b.y] } : undefined
      }
      const inside = graph.edges.filter((e) => cone.has(e.from) && cone.has(e.to))
      const outside = graph.edges.filter((e) => !(cone.has(e.from) && cone.has(e.to)))
      const curve = (edges: typeof graph.edges) =>
        edges.map((e) => segment(e.from, e.to)).filter((g): g is Segment => g !== undefined)
      const faint = curve(outside)
      const ink = curve(inside)
      const group = (kind: string, inCone: boolean) =>
        graph.nodes.filter((n) => n.kind === kind && cone.has(n.id) === inCone)
      const sets = [
        { kind: 'input', name: 'input', colour: t.tab2 },
        { kind: 'forward', name: 'forward state', colour: t.tab0 },
        { kind: 'backward', name: 'backward state', colour: t.tab1 },
      ]
      const marks = sets.flatMap(({ kind, name, colour }) => {
        const on = group(kind, true)
        const off = group(kind, false)
        return [
          ...(on.length ? [{ name, x: on.map((n) => n.x), y: on.map((n) => n.y), colour, size: 13 }] : []),
          ...(off.length
            ? [{ x: off.map((n) => n.x), y: off.map((n) => n.y), colour: t.muted, size: 9, opacity: 0.6 }]
            : []),
        ]
      })
      const outputs = graph.nodes.filter((n) => n.kind === 'output' && n.t !== s)
      const rowNames = [
        { y: 0, label: '$x$' },
        ...Array.from({ length: layers }, (_, l) =>
          bidirectional
            ? [
                { y: 2 * l + 1, label: `layer ${l + 1} →` },
                { y: 2 * l + 2, label: `layer ${l + 1} ←` },
              ]
            : [{ y: l + 1, label: `layer ${l + 1} →` }],
        ).flat(),
        { y: graph.top, label: '$y$' },
      ]
      return cartesian(
        [
          segments(faint, { colour: t.muted, width: 1, opacity: 0.6 }),
          segments(ink, { colour: t.fg, width: 2 }),
          points([
            ...marks,
            ...(outputs.length
              ? [{ x: outputs.map((n) => n.x), y: outputs.map((n) => n.y), colour: t.muted, size: 9 }]
              : []),
            { name: 'selected output', x: [s], y: [graph.top], colour: t.fg, symbol: 'diamond', size: 16 },
            {
              x: rowNames.map(() => 0.45),
              y: rowNames.map((r) => r.y),
              labels: rowNames.map((r) => r.label),
              symbol: 'none',
              labelPosition: 'left' as const,
              labelColour: t.fg,
            },
          ]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'step $t$', limits: [-0.9, steps + 0.5], ticks: { interval: 1 } },
          y: { show: false, splitLine: false, limits: [-0.6, graph.top + 0.6] },
        },
      )
    },
    [graph, cone, layers, bidirectional, steps, s, t],
  )

  const stepAxis = useMemo(() => Array.from({ length: steps }, (_, k) => k + 1), [steps])
  const buildSensitivity = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          columns([
            { x: stepAxis, height: sensitivity, width: 0.8, colour: t.tab2, name: 'input sensitivity', opacity: 0.75 },
          ]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'input step $t$', limits: [0.5, steps + 0.5], ticks: { interval: 1 } },
          y: { label: `$\\|\\partial y_{${s}}/\\partial x_t\\|$`, limits: [0, Math.max(1e-6, ...sensitivity) * 1.15] },
        },
      ),
    [stepAxis, sensitivity, steps, s, t],
  )

  const seen = graph.nodes.filter((n) => n.kind === 'input' && cone.has(n.id)).map((n) => n.t)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Which inputs an output has seen"
      caption={`The unrolled graph of a recurrent network with ${layers} layer${layers > 1 ? 's' : ''}${bidirectional ? ', each with a forward (→) and a backward (←) direction' : ' reading left to right'}. Drag the amber handle on the top row to choose an output $y_s$. The inputs (green) and states (blue forward, orange backward) that $y_s$ depends on are drawn in colour and joined by ink edges; grey marks the rest. A one-directional network's output at step $s$ has read only $x_1 \\dots x_s$. A bidirectional layer adds a backward pass whose state at step $s$ has read $x_s \\dots x_T$, so each output depends on the whole sequence, and no output exists until the last input has arrived. Stacking adds rows: each layer reads the states of the layer below at the same step. The bars below are the size of the derivative of $y_s$ with respect to each input, computed by automatic differentiation for a small randomly initialised network with ${HIDDEN} units per direction. They are exactly zero for the inputs the output has not seen, and they shrink with distance from $s$.`}
      controls={
        <>
          <NumberField
            label="steps $T$"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={3}
            max={10}
            step={1}
            integer
          />
          <NumberField
            label="layers"
            value={layers}
            onChange={(v) => set({ layers: v })}
            min={1}
            max={3}
            step={1}
            integer
          />
          <Toggle label="bidirectional" value={bidirectional} onChange={(v) => set({ bidirectional: v })} />
          <Select label="cell" value={cell} options={CELLS} onChange={(v) => set({ cell: v })} />
        </>
      }
      readouts={[
        {
          label: `inputs $y_{${s}}$ depends on`,
          value: `x${seen[0] ?? 1} … x${seen[seen.length - 1] ?? s} (${seen.length} of ${steps})`,
        },
        { label: `earliest step $y_{${s}}$ can be emitted`, value: String(bidirectional ? steps : s) },
        { label: 'parameters', value: formatNumber(parameters, { digits: 0 }) },
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart
          aspect={720 / (120 + 45 * graph.top)}
          narrowAspect={1.1}
          build={buildGraph}
          overlay={
            <DraggablePoints
              points={[[s, graph.top]]}
              constrain={inBox([1, steps], [graph.top, graph.top])}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ output: Math.round(p[0]) })
              }}
              colour={() => t.tab3}
              labels={[`selected output y${s}`]}
            />
          }
        />
        <ResponsiveChart aspect={720 / 200} narrowAspect={1.6} build={buildSensitivity} />
      </div>
    </FigureFrame>
  )
}
