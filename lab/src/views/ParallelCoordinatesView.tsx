import { useCallback, useMemo, useState } from 'react'
import { median, zscore } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'
import { brushFromAxisEvent, brushRows, parallelCoordinates, type AxisBrush, type Table } from 'omai-render/charts'
import type { Figure, Range } from 'omai-render/figure'
import { ColumnOrder, Readouts, ResponsiveChart, Select, Toggle, useTokens, type ReadoutItem } from 'omai-render/react'
import { isTabularData, toggled, useClassTable, type ClassTableInput, type TabularData } from './class-table'
import { ClassLegend, classColour } from './ClassLegend'
import { registerKind, registerView } from './registry'

export type ParallelCoordinatesPanelProps = ClassTableInput & {
  /** Axis scaling at first: each axis over its own range (`minmax`, default), or z-scores on one common range. */
  scaling?: 'minmax' | 'standard'
  /** Draw each class's per-axis medians as a bold line (default false). */
  medians?: boolean
  /** Rows drawn; above this a class-stratified sample is drawn and the readouts say so (default 3000). */
  maxRows?: number
}

type Scaling = 'minmax' | 'standard'
const SCALINGS: readonly { value: Scaling; label: string }[] = [
  { value: 'minmax', label: 'min–max (each axis its own range)' },
  { value: 'standard', label: 'standardised (z-scores, one range)' },
]

/** A series of an ECharts option, as a plain record (the builder's output is re-coloured by class name). */
type SeriesRecord = Record<string, unknown> & { name?: unknown; lineStyle?: Record<string, unknown> }

/**
 * Parallel coordinates (omai-render `parallelCoordinates`): one vertical axis per feature and one polyline per row,
 * coloured by class. Each axis is scaled to its own range (min–max) or all share one z-score range (standardised, by
 * omai-engine `zscore`), so spreads compare across axes. Drag along an axis to brush an interval: rows outside every
 * brushed interval fade. The axis chips move and flip the axes; the class chips hide or show a class. Lines are thin
 * and translucent, lighter the more rows there are; per-class median lines summarise each class.
 */
export function ParallelCoordinatesPanel({
  data,
  x,
  y,
  featureNames,
  labelNames,
  scaling: initialScaling = 'minmax',
  medians: initialMedians = false,
  maxRows = 3000,
}: ParallelCoordinatesPanelProps) {
  const t = useTokens()
  const table = useClassTable({ data, x, y, featureNames, labelNames }, maxRows)
  const { n, d, k, labels, columns } = table
  const names = table.featureNames
  const [chosenOrder, setOrder] = useState<readonly string[]>(names)
  const [chosenInverted, setInverted] = useState<readonly string[]>([])
  // The chosen order and flips, kept to the current data's features (new data starts in its own order).
  const order = useMemo(
    () => [...chosenOrder.filter((c) => names.includes(c)), ...names.filter((c) => !chosenOrder.includes(c))],
    [chosenOrder, names],
  )
  const inverted = useMemo(() => chosenInverted.filter((c) => names.includes(c)), [chosenInverted, names])
  const [scaling, setScaling] = useState<Scaling>(initialScaling)
  const [showMedians, setShowMedians] = useState(initialMedians)
  const [hidden, setHidden] = useState<ReadonlySet<number>>(() => new Set())
  const [brush, setBrush] = useState<AxisBrush>({})

  // The plotted values: raw on per-axis ranges, or z-scores on one range shared by every axis.
  const values = useMemo(
    () => (scaling === 'standard' ? columns.map((c) => toFlat(zscore(c))) : columns.map((c) => Array.from(c))),
    [columns, scaling],
  )
  const ranges = useMemo((): Readonly<Record<string, Range>> | undefined => {
    if (scaling !== 'standard') return undefined
    let lo = Number.POSITIVE_INFINITY
    let hi = Number.NEGATIVE_INFINITY
    for (const v of values) for (const u of v) if (Number.isFinite(u)) [lo, hi] = [Math.min(lo, u), Math.max(hi, u)]
    const common: Range = Number.isFinite(lo) ? [lo, hi] : [0, 1]
    return Object.fromEntries(names.map((c) => [c, common]))
  }, [scaling, values, names])
  // The visible rows as a table grouped by class.
  const visible = useMemo((): Table => {
    const rows: number[][] = []
    const groups: number[] = []
    for (let i = 0; i < n; i++) {
      const c = labels[i] ?? 0
      if (hidden.has(c)) continue
      rows.push(values.map((v) => v[i] ?? Number.NaN))
      groups.push(c)
    }
    return {
      columns: names,
      rows,
      ...(table.labelled
        ? { groups, groupNames: Object.fromEntries(table.labelNames.map((name, c) => [String(c), name])) }
        : {}),
    }
  }, [n, labels, hidden, values, names, table.labelled, table.labelNames])
  const inside = useMemo(
    () => (Object.keys(brush).length === 0 ? null : new Set(brushRows(visible, brush))),
    [visible, brush],
  )
  const counts = useMemo(() => {
    const out = new Array<number>(k).fill(0)
    visible.groups?.forEach((c, i) => {
      if (!inside || inside.has(i)) out[Number(c)] = (out[Number(c)] ?? 0) + 1
    })
    // Hidden classes keep their full count, so their chips still say what they hold.
    for (const c of hidden) out[c] = labels.filter((l) => l === c).length
    return out
  }, [visible, inside, k, hidden, labels])
  const perClassMedians = useMemo(
    () =>
      Array.from({ length: k }, (_, c) =>
        values.map((v) => {
          const mine = v.filter((_, i) => labels[i] === c)
          return mine.length ? median(mine) : Number.NaN
        }),
      ),
    [values, labels, k],
  )
  // Lighter the more rows there are, so the density of lines, not the last class drawn, sets the colour.
  const opacity = Math.min(0.5, Math.max(0.04, 25 / Math.max(n, 1) ** 0.75))
  const classOf = useMemo(() => new Map(table.labelNames.map((name, c) => [name, c])), [table.labelNames])

  const build = useCallback(
    (fig: Figure) => {
      const option = parallelCoordinates(visible, {
        figure: fig,
        brush,
        order,
        inverted,
        opacity,
        width: 1,
        legend: false,
        ...(ranges ? { ranges } : {}),
      })
      // The builder colours groups by their order among the visible ones; keep each class's own colour instead.
      const series = (Array.isArray(option.series) ? option.series : []) as SeriesRecord[]
      const recoloured: SeriesRecord[] = series.map((s) => {
        const c = typeof s.name === 'string' ? classOf.get(s.name) : undefined
        return c === undefined ? s : { ...s, lineStyle: { ...s.lineStyle, color: classColour(t, c) } }
      })
      if (showMedians)
        for (let c = 0; c < k; c++) {
          if (hidden.has(c)) continue
          // The builder's axes follow `order`, so the medians are permuted the same way.
          const row = order.map((name) => perClassMedians[c]?.[names.indexOf(name)] ?? Number.NaN)
          // A background-coloured casing under each median line separates it from the thin lines of its own class.
          for (const [width, color, z] of [
            [5, t.bg, 3],
            [2.5, classColour(t, c), 4],
          ] as const)
            recoloured.push({
              name: `${table.labelNames[c]} median`,
              type: 'parallel',
              data: [row],
              silent: true,
              lineStyle: { width, color, opacity: 1 },
              z,
            })
        }
      return { ...option, series: recoloured } as typeof option
    },
    [
      visible,
      brush,
      order,
      inverted,
      opacity,
      ranges,
      classOf,
      showMedians,
      k,
      hidden,
      perClassMedians,
      names,
      table.labelNames,
      t,
    ],
  )
  const onEvents = useMemo(
    () => ({ axisareaselected: (event: unknown) => setBrush((b) => brushFromAxisEvent(b, event)) }),
    [],
  )
  const brushedAxes = Object.keys(brush).length
  const changed = brushedAxes > 0 || inverted.length > 0 || order.some((c, j) => c !== names[j])
  const items: ReadoutItem[] = [
    { label: 'rows', value: table.total > n ? `${n} drawn of ${table.total} (stratified sample)` : String(n) },
    { label: 'axes', value: String(d) },
    ...(inside
      ? [
          {
            label: 'inside the brushes',
            value: `${inside.size} of ${visible.rows.length} (${brushedAxes} ${brushedAxes === 1 ? 'axis' : 'axes'} brushed)`,
          },
        ]
      : []),
  ]

  return (
    <div className="flex w-full flex-col gap-2">
      <div className="flex flex-wrap items-end gap-3">
        <Select
          label="scaling"
          value={scaling}
          options={SCALINGS}
          onChange={(v) => {
            setScaling(v)
            setBrush({})
          }}
          width={260}
        />
        <Toggle label="class medians" value={showMedians} onChange={setShowMedians} width="auto" />
        <button
          type="button"
          disabled={!changed}
          className="h-8 rounded-md border border-input px-2 text-sm hover:bg-muted disabled:opacity-50"
          onClick={() => {
            setBrush({})
            setInverted([])
            setOrder(names)
          }}
        >
          Reset axes and brushes
        </button>
      </div>
      <ColumnOrder label="axes" order={order} onOrder={setOrder} inverted={inverted} onInvert={setInverted} />
      {table.labelled && (
        <ClassLegend
          names={table.labelNames}
          counts={counts}
          hidden={hidden}
          onToggle={(c) => {
            setHidden((h) => toggled(h, c))
            setBrush({})
          }}
        />
      )}
      <ResponsiveChart aspect={720 / 320} narrowAspect={1.2} build={build} onEvents={onEvents} />
      <Readouts items={items} />
    </div>
  )
}

registerKind('dataset', isTabularData)
registerView<TabularData>({
  key: 'dataset/parallel',
  kind: 'dataset',
  description: 'Parallel coordinates: one axis per feature and one polyline per row, coloured by class, with brushing.',
  title: (d) => `Parallel coordinates: ${d.meta.name || 'data'}`,
  render: (d) => <ParallelCoordinatesPanel data={d} />,
})
