import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, lines, points, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  alongAxis,
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { madeConnectivity, type DegreeRule, type Ordering } from '../_shared/made'
import { cellsOf, columnAxis, faintCell, rowAxis, SEQUENTIAL, topRowFirst } from '../_shared/grid-chart'

const ORDERINGS: { value: Ordering; label: string }[] = [
  { value: 'natural', label: 'natural: $x_1, x_2, \\dots$' },
  { value: 'reversed', label: 'reversed' },
  { value: 'random', label: 'random (seeded)' },
]
const DEGREES: { value: DegreeRule; label: string }[] = [
  { value: 'cyclic', label: 'cyclic: $1, 2, \\dots, d - 1, 1, \\dots$' },
  { value: 'random', label: 'random (seeded), as in MADE' },
]
const DEPTHS: { value: 1 | 2; label: string }[] = [
  { value: 1, label: '1' },
  { value: 2, label: '2' },
]

/** x positions of n units spread over [0, d − 1]. */
const spread = (n: number, d: number): number[] =>
  Array.from({ length: n }, (_, i) => (n === 1 ? (d - 1) / 2 : (i * (d - 1)) / (n - 1)))

/**
 * A MADE network drawn layer by layer: inputs at the bottom, hidden layers, outputs at the top, every unit labelled
 * with its degree and every weight its mask keeps drawn as a line. The selected output's paths are highlighted, and
 * the matrix beside it shows which inputs each output depends on.
 */
export function MadeConnectivity() {
  const t = useTokens()
  const { values, set } = useParams({
    d: 4,
    width: 5,
    depth: 1 as 1 | 2,
    ordering: 'natural' as Ordering,
    degrees: 'cyclic' as DegreeRule,
    seed: 1,
    output: 3,
  })
  const { d, width, depth, ordering, degrees, seed } = values
  const out = Math.min(values.output, d - 1)

  const net = useMemo(
    () =>
      madeConnectivity(
        d,
        Array.from({ length: depth }, () => width),
        { ordering, degrees, seed },
      ),
    [d, width, depth, ordering, degrees, seed],
  )
  const top = depth + 1

  const drawing = useMemo(() => {
    // Units per level: inputs (level 0), hidden layers, outputs (level top).
    const xs = [cellsOf(d), ...net.hidden.map((h) => spread(h.length, d)), cellsOf(d)]
    const labels = [net.order, ...net.hidden, net.order].map((level) => level.map(String))
    // Which units lie on a path into the selected output, walking down from it.
    const live: boolean[][] = xs.map((x) => x.map(() => false))
    const topLive = live[top]
    if (topLive) topLive[out] = true
    for (let l = top; l >= 1; l--) {
      const m = net.masks[l - 1] ?? []
      const below = live[l - 1] ?? []
      m.forEach((row, u) => {
        if (row.some((on, v) => on === 1 && live[l]?.[v] === true)) below[u] = true
      })
    }
    const all = { x: [] as number[], y: [] as number[] }
    const lit = { x: [] as number[], y: [] as number[] }
    net.masks.forEach((m, l) =>
      m.forEach((row, u) =>
        row.forEach((on, v) => {
          if (on !== 1) return
          const target = live[l + 1]?.[v] && live[l]?.[u] ? lit : all
          target.x.push(xs[l]?.[u] ?? 0, xs[l + 1]?.[v] ?? 0, Number.NaN)
          target.y.push(l, l + 1, Number.NaN)
        }),
      ),
    )
    return { xs, labels, all, lit }
  }, [net, d, top, out])

  const buildNet = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = [
        lines([
          { name: 'kept weight', x: drawing.all.x, y: drawing.all.y, colour: t.muted, width: 1, opacity: 0.5 },
          { name: 'path into the selected output', x: drawing.lit.x, y: drawing.lit.y, colour: t.tab0, width: 2 },
        ]),
      ]
      const colours = [t.tab0, t.tab2, t.tab2, t.tab1]
      drawing.xs.forEach((x, l) => {
        const level = l === 0 ? 0 : l === top ? 3 : l
        layers.push(
          points([
            {
              name: l === 0 ? 'inputs' : l === top ? 'outputs' : `hidden layer ${l}`,
              x,
              y: x.map(() => l),
              colour: colours[level] ?? t.fg,
              size: 18,
              labels: drawing.labels[l] ?? [],
              labelPosition: 'inside' as const,
              labelColour: '#ffffff',
            },
          ]),
        )
      })
      return cartesian(layers, {
        figure: fig,
        legend: false,
        x: { limits: [-0.6, d - 0.4], show: false, splitLine: false },
        y: {
          limits: [-0.5, top + 0.5],
          splitLine: false,
          ticks: { interval: 1 },
          format: (v) => (v === 0 ? 'inputs' : v === top ? 'outputs' : Number.isInteger(v) ? `hidden ${v}` : ''),
        },
      })
    },
    [drawing, t, d, top],
  )

  const buildMatrix = useCallback(
    (fig: Figure) => {
      const z = net.depends.map((row) => row.map((on) => (on ? 1 : 0)))
      return cartesian(
        [
          heatmap(topRowFirst(z), {
            x: cellsOf(d),
            y: cellsOf(d),
            smooth: 'cells',
            ramp: [faintCell(t.mode), SEQUENTIAL[SEQUENTIAL.length - 3] ?? t.fg],
            range: [0, 1],
            colourBar: false,
          }),
          points([{ x: [-0.75], y: [d - 1 - out], colour: t.tab1, symbol: 'triangle', size: 9, symbolRotate: -90 }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: columnAxis('input $j$', d, { format: (v) => (Number.isInteger(v) ? `x${v + 1}` : '') }),
          y: rowAxis('output $i$', d),
        },
      )
    },
    [net, d, out, t],
  )

  const handle = (
    <DraggablePoints
      points={[[out, top]]}
      labels={['selected output']}
      colour={t.tab1}
      radius={9}
      constrain={chain(alongAxis('x', top), onGrid(1), inBox([0, d - 1], [top, top]))}
      onChange={(pts) => {
        const p = pts[0]
        if (p) set({ output: Math.round(p[0]) })
      }}
    />
  )

  const sees = net.depends[out]
    ?.map((on, j) => (on ? `x${j + 1}` : ''))
    .filter((s) => s !== '')
    .join(', ')
  const allowed = net.order.reduce((s, oi) => s + net.order.filter((oj) => oj < oi).length, 0)
  const actual = net.depends.flat().filter(Boolean).length

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="MADE: masks that make an autoencoder autoregressive"
      caption="Left: a MADE network with inputs at the bottom and outputs at the top. Each unit shows its degree: an input's position in the ordering, and for a hidden unit the largest input degree it may see. A weight is kept (grey line) when it runs from a unit of degree $m$ to a hidden unit of degree at least $m$, or to an output of degree greater than $m$. Drag the handle along the top row of outputs (orange) to select one: the blue lines are its paths back to the inputs. Right: which inputs each output depends on (blue cells), with the selected output marked by an orange triangle. With the natural ordering the matrix is strictly lower triangular, so output $i$ is a valid conditional $p(x_i \mid x_{<i})$ and the product of the outputs is a normalised joint distribution. Another ordering permutes the triangle. Random hidden degrees can leave a hidden degree unused, which removes some allowed dependencies; the readout counts them."
      controls={
        <>
          <NumberField label="inputs $d$" value={d} onChange={(v) => set({ d: v })} min={3} max={6} step={1} integer />
          <NumberField
            label="hidden width"
            value={width}
            onChange={(v) => set({ width: v })}
            min={2}
            max={10}
            step={1}
            integer
          />
          <Choice label="hidden layers" value={depth} options={DEPTHS} onChange={(v) => set({ depth: v })} />
          <Select label="ordering" value={ordering} options={ORDERINGS} onChange={(v) => set({ ordering: v })} />
          <Select label="hidden degrees" value={degrees} options={DEGREES} onChange={(v) => set({ degrees: v })} />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={99} step={1} integer />
        </>
      }
      readouts={[
        {
          label: `output ${out + 1} (degree ${net.order[out] ?? 0}) depends on`,
          value: sees === '' ? 'nothing: a bias only' : (sees ?? ''),
        },
        { label: 'weights kept by the masks', value: `${net.kept} of ${net.total}` },
        { label: 'dependencies allowed by the ordering', value: String(allowed) },
        { label: 'dependencies the network has', value: String(actual) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart className="min-w-0 md:col-span-2" aspect={480 / 300} build={buildNet} overlay={handle} />
        <ResponsiveChart className="min-w-0" square build={buildMatrix} />
      </div>
    </FigureFrame>
  )
}
