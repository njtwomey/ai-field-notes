import { useCallback, useMemo, useState } from 'react'
import { gaussianKde, histogramBinEdges, pearson } from 'omai-engine/stats'
import { linspace, toFlat } from 'omai-engine/tensor'
import { cartesian, histogram, lines, points, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { Brush, Controls, Readouts, ResponsiveChart, Toggle, useTokens, type DataRect, Select } from 'omai-render/react'
import { divergingRamp, sampleRamp } from 'omai-render/theme'
import {
  isTabularData,
  toggled,
  useClassTable,
  type ClassTable,
  type ClassTableInput,
  type TabularData,
} from './class-table'
import { ClassLegend, classColour } from './ClassLegend'
import { registerKind, registerView } from './registry'

export type PairPlotPanelProps = ClassTableInput & {
  /** The features drawn first (column indices); default the first `maxFeatures`. */
  features?: readonly number[]
  /** The most features drawn at once (default 8); with more, chips choose them. */
  maxFeatures?: number
  /** Rows drawn; above this a class-stratified sample is drawn and the readouts say so (default 2000). */
  maxRows?: number
  /** The diagonal at first: per-class histograms on shared bins, or per-class KDE curves (default histogram). */
  diagonal?: 'histogram' | 'kde'
  /** The upper triangle at first: the mirrored scatter, or Pearson's r overall and per class (default correlation). */
  upper?: 'scatter' | 'correlation'
}

type Range = readonly [number, number]
type Selection = { x: number; y: number; rect: DataRect }

const KDE_POINTS = 80
/** The diverging ramp sampled at 21 steps of r from −1 to 1. */
const TINTS = sampleRamp(divergingRamp('rdbu'), 21)

/**
 * A scatter matrix of a labelled dataset: per-class histograms (or KDE curves, omai-engine `gaussianKde`) of each
 * feature down the diagonal, the pairwise scatters below it, and above it either the mirrored scatters or the
 * correlations (omai-engine `pearson`). Columns share x and rows share y, so a feature has one scale down its column
 * and across its row. Drag a rectangle in any scatter to select the rows inside it: they keep their class colour in
 * every panel and the rest fade; press without dragging to clear it. The class chips hide or show a class in every
 * panel.
 */
export function PairPlotPanel({
  data,
  x,
  y,
  featureNames,
  labelNames,
  features: initialFeatures,
  maxFeatures = 8,
  maxRows = 2000,
  diagonal = 'histogram',
  upper = 'correlation',
}: PairPlotPanelProps) {
  const t = useTokens()
  const table = useClassTable({ data, x, y, featureNames, labelNames }, maxRows)
  const [chosen, setChosen] = useState<number[]>(() =>
    (initialFeatures ?? Array.from({ length: table.d }, (_, j) => j)).slice(0, maxFeatures),
  )
  const features = useMemo(() => chosen.filter((j) => j < table.d), [chosen, table.d])
  const [diag, setDiag] = useState(diagonal)
  const [top, setTop] = useState(upper)
  const [hidden, setHidden] = useState<ReadonlySet<number>>(() => new Set())
  const [selection, setSelection] = useState<Selection | null>(null)

  const { columns, labels, n, k } = table
  // Rows shown (class not hidden) and selected (inside the brushed rectangle); selected is null with no brush.
  const shown = useMemo(() => Uint8Array.from(labels, (c) => (hidden.has(c) ? 0 : 1)), [labels, hidden])
  const selected = useMemo(() => {
    if (!selection) return null
    const a = columns[selection.x]
    const b = columns[selection.y]
    const { x: rx, y: ry } = selection.rect
    return Uint8Array.from(shown, (s, i) => {
      const u = a?.[i] ?? Number.NaN
      const v = b?.[i] ?? Number.NaN
      return s && u >= rx[0] && u <= rx[1] && v >= ry[0] && v <= ry[1] ? 1 : 0
    })
  }, [selection, columns, shown])
  const active = selected ?? shown
  const counts = useMemo(() => {
    const out = new Array<number>(k).fill(0)
    labels.forEach((c, i) => {
      if (active[i]) out[c] = (out[c] ?? 0) + 1
    })
    return out
  }, [labels, active, k])

  // Shared bins per feature (Sturges' rule, omai-engine `histogramBinEdges`) from every drawn row, so hiding a class
  // or brushing never moves them; each feature's axis range is its rows' extent, padded.
  const edges = useMemo(
    () => columns.map((c) => (c.length ? toFlat(histogramBinEdges(c, { bins: 'sturges' })) : [0, 1])),
    [columns],
  )
  const ranges = useMemo(
    () =>
      edges.map((e): Range => {
        const lo = e[0] ?? 0
        const hi = e[e.length - 1] ?? 1
        const pad = 0.05 * (hi - lo || 1)
        return [lo - pad, hi + pad]
      }),
    [edges],
  )

  const m = features.length
  const selectedCount = selected ? selected.reduce((a, b) => a + b, 0) : null

  return (
    <div className="flex min-w-0 flex-col gap-3">
      <Controls>
        <Toggle
          label="KDE curves on the diagonal"
          value={diag === 'kde'}
          onChange={(on) => setDiag(on ? 'kde' : 'histogram')}
        />
        <Select
          label="upper triangle"
          value={top}
          onChange={setTop}
          options={[
            { value: 'correlation', label: 'correlation (r)' },
            { value: 'scatter', label: 'scatter (mirrored)' },
          ]}
        />
        <button
          type="button"
          className="rounded-md border border-border px-2 py-1 text-xs disabled:opacity-40"
          disabled={!selection}
          onClick={() => setSelection(null)}
        >
          Clear selection
        </button>
      </Controls>
      {table.d > maxFeatures && (
        <div className="flex flex-col gap-1">
          <div className="text-xs text-muted-foreground">features (2 to {maxFeatures})</div>
          <div className="flex flex-wrap gap-1">
            {table.featureNames.map((name, j) => {
              const on = features.includes(j)
              const blocked = on ? features.length <= 2 : features.length >= maxFeatures
              return (
                <button
                  key={name}
                  type="button"
                  aria-pressed={on}
                  disabled={blocked}
                  className={`rounded-full border px-2 py-0.5 text-xs ${on ? 'border-foreground' : 'border-border text-muted-foreground'} disabled:cursor-not-allowed`}
                  onClick={() => {
                    setChosen(on ? features.filter((f) => f !== j) : [...features, j].sort((a, b) => a - b))
                    setSelection(null)
                  }}
                >
                  {name}
                </button>
              )
            })}
          </div>
        </div>
      )}
      {table.labelled && (
        <div className="flex flex-col gap-1">
          <div className="text-xs text-muted-foreground">classes (click to hide or show)</div>
          <ClassLegend
            names={table.labelNames}
            counts={counts}
            hidden={hidden}
            onToggle={(c) => setHidden((h) => toggled(h, c))}
          />
        </div>
      )}
      <div className="grid gap-1" style={{ gridTemplateColumns: `repeat(${m}, minmax(0, 1fr))` }}>
        {features.flatMap((fy, r) =>
          features.map((fx, c) => {
            const key = `${fy}-${fx}`
            const outer = { x: r === m - 1, y: c === 0 }
            if (r === c)
              return (
                <DiagonalCell
                  key={key}
                  table={table}
                  f={fx}
                  edges={edges[fx] ?? []}
                  range={ranges[fx] ?? [0, 1]}
                  kde={diag === 'kde'}
                  hidden={hidden}
                  active={active}
                  shown={selected ? shown : null}
                  showX={outer.x}
                />
              )
            if (r < c && top === 'correlation')
              return <CorrelationCell key={key} table={table} fx={fx} fy={fy} active={active} hidden={hidden} />
            return (
              <ScatterCell
                key={key}
                table={table}
                fx={fx}
                fy={fy}
                xRange={ranges[fx] ?? [0, 1]}
                yRange={ranges[fy] ?? [0, 1]}
                hidden={hidden}
                active={active}
                rest={selected ? shown : null}
                showX={outer.x}
                showY={outer.y}
                brush={selection && selection.x === fx && selection.y === fy ? selection.rect : null}
                onBrush={(rect) => setSelection(rect ? { x: fx, y: fy, rect } : null)}
                muted={t.muted}
              />
            )
          }),
        )}
      </div>
      <Readouts
        items={[
          { label: 'rows', value: table.total > n ? `${n} drawn of ${table.total} (stratified sample)` : String(n) },
          ...(selectedCount !== null ? [{ label: 'selected', value: `${selectedCount} of ${n}` }] : []),
        ]}
      />
    </div>
  )
}

/** A feature's per-class histograms on shared bins, or KDE curves scaled to counts per bin, on the feature's range. */
function DiagonalCell({
  table,
  f,
  edges,
  range,
  kde,
  hidden,
  active,
  shown,
  showX,
}: {
  table: ClassTable
  f: number
  edges: readonly number[]
  range: Range
  kde: boolean
  hidden: ReadonlySet<number>
  active: Uint8Array
  /** Under a brush: every shown row, drawn muted so the selection reads as part of the whole. */
  shown: Uint8Array | null
  showX: boolean
}) {
  const t = useTokens()
  const build = useCallback(
    (fig: Figure) => {
      const column = table.columns[f] ?? new Float64Array(0)
      const values = (keep: (i: number) => boolean) => Array.from(column).filter((_, i) => keep(i))
      const width = (edges[1] ?? 1) - (edges[0] ?? 0)
      const layers = []
      if (shown)
        layers.push(
          histogram(
            values((i) => !!shown[i]),
            { bins: edges, name: 'all shown', colour: t.muted, opacity: 0.35 },
          ),
        )
      for (let c = 0; c < table.k; c++) {
        if (hidden.has(c)) continue
        const v = values((i) => table.labels[i] === c && !!active[i])
        const name = table.labelNames[c] ?? `class ${c}`
        const colour = classColour(t, c)
        if (!kde) {
          if (v.length) layers.push(histogram(v, { bins: edges, name, colour, opacity: 0.55 }))
          continue
        }
        if (v.length < 2) continue
        const grid = toFlat(linspace(range[0], range[1], KDE_POINTS))
        try {
          // Counts per bin (density × rows × bin width), so the curves read like the histogram.
          const density = toFlat(gaussianKde(v).evaluate(grid)).map((p) => p * v.length * width)
          layers.push(lines([{ name, x: grid, y: density, colour, width: 1.6, area: true, opacity: 0.9 }]))
        } catch {
          // A class with no spread (all values equal) has no kernel estimate.
        }
      }
      return cartesian(layers, {
        figure: fig,
        legend: false,
        tooltip: false,
        x: { label: showX ? (table.featureNames[f] ?? '') : '', limits: range, show: showX, splitLine: false },
        y: { show: false, splitLine: false },
      })
    },
    [table, f, edges, range, kde, hidden, active, shown, showX, t],
  )
  return <ResponsiveChart square build={build} />
}

/** Two features as a scatter by class (explicit class colours), brushable; rows outside a selection faded. */
function ScatterCell({
  table,
  fx,
  fy,
  xRange,
  yRange,
  hidden,
  active,
  rest,
  showX,
  showY,
  brush,
  onBrush,
  muted,
}: {
  table: ClassTable
  fx: number
  fy: number
  xRange: Range
  yRange: Range
  hidden: ReadonlySet<number>
  active: Uint8Array
  /** Under a brush: the shown rows, of which those not selected are drawn faded. */
  rest: Uint8Array | null
  showX: boolean
  showY: boolean
  brush: DataRect | null
  onBrush: (rect: DataRect | null) => void
  muted: string
}) {
  const t = useTokens()
  const build = useCallback(
    (fig: Figure) => {
      const a = table.columns[fx] ?? new Float64Array(0)
      const b = table.columns[fy] ?? new Float64Array(0)
      const pick = (keep: (i: number) => boolean) => {
        const xs: number[] = []
        const ys: number[] = []
        for (let i = 0; i < table.n; i++)
          if (keep(i)) {
            xs.push(a[i] ?? 0)
            ys.push(b[i] ?? 0)
          }
        return { x: xs, y: ys }
      }
      const sets: PointSet[] = []
      if (rest)
        sets.push({
          name: 'not selected',
          ...pick((i) => !!rest[i] && !active[i]),
          colour: muted,
          opacity: 0.25,
          size: 3,
        })
      for (let c = 0; c < table.k; c++) {
        if (hidden.has(c)) continue
        const on = pick((i) => table.labels[i] === c && !!active[i])
        if (on.x.length)
          sets.push({ name: table.labelNames[c] ?? `class ${c}`, ...on, colour: classColour(t, c), size: 4 })
      }
      return cartesian(sets.length ? [points(sets)] : [], {
        figure: fig,
        legend: false,
        tooltip: false,
        x: { label: showX ? (table.featureNames[fx] ?? '') : '', limits: xRange, show: showX, splitLine: false },
        y: { label: showY ? (table.featureNames[fy] ?? '') : '', limits: yRange, show: showY, splitLine: false },
      })
    },
    [table, fx, fy, xRange, yRange, hidden, active, rest, showX, showY, muted, t],
  )
  return <ResponsiveChart square build={build} overlay={<Brush value={brush} onChange={onBrush} />} />
}

/** Pearson's r of two features over the shown (or selected) rows: overall, then per class in its colour. */
function CorrelationCell({
  table,
  fx,
  fy,
  active,
  hidden,
}: {
  table: ClassTable
  fx: number
  fy: number
  active: Uint8Array
  hidden: ReadonlySet<number>
}) {
  const t = useTokens()
  const { overall, perClass } = useMemo(() => {
    const r = (keep: (i: number) => boolean) => {
      const a: number[] = []
      const b: number[] = []
      for (let i = 0; i < table.n; i++)
        if (keep(i)) {
          a.push(table.columns[fx]?.[i] ?? 0)
          b.push(table.columns[fy]?.[i] ?? 0)
        }
      return a.length > 2 ? pearson(a, b).statistic : Number.NaN
    }
    return {
      overall: r((i) => !!active[i]),
      perClass: table.labelled
        ? table.labelNames.map((_, c) => (hidden.has(c) ? null : r((i) => !!active[i] && table.labels[i] === c)))
        : [],
    }
  }, [table, fx, fy, active, hidden])
  const show = (v: number) => (Number.isFinite(v) ? v.toFixed(2) : '–')
  const tint = Number.isFinite(overall) ? TINTS[Math.round((overall + 1) * 10)] : undefined
  const background = tint
    ? `color-mix(in srgb, ${tint} ${Math.round(25 * Math.abs(overall))}%, transparent)`
    : undefined
  return (
    <div
      className="@container flex aspect-square flex-col items-center justify-center gap-0.5 overflow-hidden rounded-sm border border-border/60 p-1 text-center"
      style={{ background }}
      title={`Pearson's r between ${table.featureNames[fx] ?? ''} and ${table.featureNames[fy] ?? ''}`}
    >
      <div className="font-mono text-xs font-medium tabular-nums @[7rem]:text-base">r = {show(overall)}</div>
      {perClass.map((v, c) =>
        v === null ? null : (
          <div
            key={c}
            className="max-w-full truncate font-mono text-[10px] tabular-nums @[7rem]:text-xs"
            style={{ color: classColour(t, c) }}
          >
            <span className="hidden @[9rem]:inline">{table.labelNames[c]} </span>
            {show(v)}
          </div>
        ),
      )}
    </div>
  )
}

registerKind('dataset', isTabularData)
registerView<TabularData>({
  key: 'dataset/pairs',
  kind: 'dataset',
  description: 'A scatter matrix: per-class histograms on the diagonal, pairwise scatters below, correlations above.',
  title: (d) => `Pair plot: ${d.meta.name || 'data'}`,
  render: (d) => <PairPlotPanel data={d} />,
})
