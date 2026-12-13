/**
 * Multi-feature views of tabular data on omai: a pair plot (omai-render `scatterMatrix` with a rectangle brush in any
 * scatter panel), parallel coordinates (`parallelCoordinates` with axis brushes, reordering and flipping) and Andrews
 * curves. Data from omai-engine: Iris, blobs with nuisance features, and Gaussian classes in eight dimensions.
 */
import { type ReactNode, useCallback, useMemo, useRef, useState } from 'react'
import { generate, shuffleRows, withNuisanceFeatures } from 'omai-engine/data'
import type { ClassificationData, Generated } from 'omai-engine/data'
import { blobs, gaussianClasses, iris } from 'omai-engine/datasets'
import { foldIn, key } from 'omai-engine/random'
import { zscore } from 'omai-engine/stats'
import { toArray, toFlat } from 'omai-engine/tensor'
import {
  type AxisBrush,
  brushFromAxisEvent,
  brushRows,
  cartesian,
  lines,
  parallelCoordinates,
  scatterMatrix,
  scatterMatrixCells,
  type Table,
} from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Backdrop,
  ColumnOrder,
  FigureFrame,
  ResponsiveChart,
  useOverlay,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'

/** A classification dataset as a table: one column per feature, the class as the group. */
function tableOf(data: ClassificationData, names?: readonly string[]): Table {
  return {
    columns: names ?? data.featureNames,
    rows: toArray(data.x) as number[][],
    groups: Array.from(toFlat(data.y)),
    groupNames: Object.fromEntries(data.classes.map((c, i) => [String(i), c])),
  }
}

const numbered = (d: number) => Array.from({ length: d }, (_, j) => `x${j + 1}`)
const IRIS = tableOf(iris())

/** Three Gaussian classes in 8 dimensions that differ in x1–x4 only; x5–x8 have the same distribution in every class. */
const MEANS_8D = [
  [0, 0, 0, 0, 0, 0, 0, 0],
  [2.2, 1.6, 0, 0, 0, 0, 0, 0],
  [0.4, 2.4, -2, 1.2, 0, 0, 0, 0],
]

/** Blobs in x1 and x2 plus three standard-normal nuisance features, rows shuffled. */
function blobsWithNuisance(): Table {
  const k = key(3)
  const base = generate(blobs, { knobs: { n: 450, centers: 3 }, key: foldIn(k, 0) })
  const wide = withNuisanceFeatures(base, { count: 3, key: foldIn(k, 1) })
  return tableOf(shuffleRows(wide.data, foldIn(k, 2)), numbered(5))
}

/** The eight-dimensional Gaussian classes plus eight nuisance features (16 columns), rows shuffled. */
function wideGaussians(): Table {
  const k = key(5)
  const base: Generated<ClassificationData> = gaussianClasses(foldIn(k, 0), { means: MEANS_8D, n: 1500 })
  const wide = withNuisanceFeatures(base, { count: 8, key: foldIn(k, 1) })
  return tableOf(shuffleRows(wide.data, foldIn(k, 2)), numbered(16))
}

type Choice = { label: string; make: () => Table; purpose: string }
type PairKey = 'iris' | 'blobs' | 'wide'

const PAIR_DATA: Record<PairKey, Choice> = {
  iris: {
    label: 'Iris (4 measurements)',
    make: () => IRIS,
    purpose:
      'Which measurements separate the three Iris species: petal length and width split setosa off completely, and sepal width barely separates anything.',
  },
  blobs: {
    label: 'blobs + 3 nuisance features',
    make: blobsWithNuisance,
    purpose:
      'Three blobs in x1 and x2 plus three pure-noise features: only the x1–x2 panels separate the classes, and every panel with a noise feature shows the classes on top of each other.',
  },
  wide: {
    label: '8-D Gaussians + 8 nuisance (16 features)',
    make: wideGaussians,
    purpose:
      'Sixteen features are too many panels: pick up to eight. Only x1–x4 carry class information; compare a pair of them with a pair of noise features.',
  },
}
const PAIR_OPTIONS = (Object.keys(PAIR_DATA) as PairKey[]).map((value) => ({ value, label: PAIR_DATA[value].label }))

/** The table restricted to some columns. */
function pick(table: Table, columns: readonly number[]): Table {
  return {
    ...table,
    columns: columns.map((j) => table.columns[j]),
    rows: table.rows.map((r) => columns.map((j) => r[j])),
  }
}

/** A rectangle brushed in one scatter panel: its two columns and the interval kept on each. */
type PanelBrush = { x: number; y: number; xr: [number, number]; yr: [number, number] }

/**
 * A rectangle brush over a scatter matrix: press in an off-diagonal panel and drag; the rows inside the rectangle are
 * selected. A press without a drag clears it. The panels are placed by `scatterMatrixCells` for the figure drawn.
 */
function MatrixBrush({
  table,
  figure,
  value,
  onChange,
}: {
  table: Table
  figure: Figure | null
  value: PanelBrush | null
  onChange: (b: PanelBrush | null) => void
}): ReactNode {
  const { pixelOf } = useOverlay()
  const cells = useMemo(() => (figure ? scatterMatrixCells(table, { figure }) : []), [table, figure])
  const [start, setStart] = useState<{ cell: number; at: [number, number] } | null>(null)
  const toData = (c: (typeof cells)[number], [px, py]: readonly [number, number]): [number, number] => [
    c.xRange[0] + ((px - c.rect.x) / c.rect.width) * (c.xRange[1] - c.xRange[0]),
    c.yRange[1] - ((py - c.rect.y) / c.rect.height) * (c.yRange[1] - c.yRange[0]),
  ]
  const brushOf = (k: number, a: [number, number], b: [number, number]): PanelBrush => {
    const c = cells[k]
    return {
      x: table.columns.indexOf(c.x),
      y: table.columns.indexOf(c.y),
      xr: [Math.min(a[0], b[0]), Math.max(a[0], b[0])],
      yr: [Math.min(a[1], b[1]), Math.max(a[1], b[1])],
    }
  }
  let shape: ReactNode = null
  if (value) {
    const c = cells.find((q) => q.x === table.columns[value.x] && q.y === table.columns[value.y])
    if (c) {
      const sx = (v: number) => c.rect.x + ((v - c.xRange[0]) / (c.xRange[1] - c.xRange[0])) * c.rect.width
      const sy = (v: number) => c.rect.y + ((c.yRange[1] - v) / (c.yRange[1] - c.yRange[0])) * c.rect.height
      shape = (
        <rect
          x={sx(value.xr[0])}
          y={sy(value.yr[1])}
          width={Math.max(1, sx(value.xr[1]) - sx(value.xr[0]))}
          height={Math.max(1, sy(value.yr[0]) - sy(value.yr[1]))}
          fill="var(--wb-accent, #1f77b4)"
          fillOpacity={0.12}
          stroke="var(--wb-accent, #1f77b4)"
          strokeDasharray="4 3"
          pointerEvents="none"
        />
      )
    }
  }
  return (
    <g>
      <Backdrop
        onPointerDown={(e) => {
          const p = pixelOf(e)
          const k = cells.findIndex(
            (c) =>
              !c.diagonal &&
              p[0] >= c.rect.x &&
              p[0] <= c.rect.x + c.rect.width &&
              p[1] >= c.rect.y &&
              p[1] <= c.rect.y + c.rect.height,
          )
          onChange(null)
          if (k < 0) return
          e.currentTarget.setPointerCapture(e.pointerId)
          setStart({ cell: k, at: toData(cells[k], p) })
        }}
        onPointerMove={(e) => {
          if (start === null || !e.currentTarget.hasPointerCapture(e.pointerId)) return
          onChange(brushOf(start.cell, start.at, toData(cells[start.cell], pixelOf(e))))
        }}
        onPointerUp={() => setStart(null)}
      />
      {shape}
    </g>
  )
}

export function PairPlotSpecimen() {
  const { values, set } = useParams({ which: 'iris' as PairKey })
  const which = values.which
  const data = useMemo(() => PAIR_DATA[which].make(), [which])
  const [picked, setPicked] = useState<{ which: PairKey; columns: number[] } | null>(null)
  const columns =
    picked?.which === which ? picked.columns : which === 'wide' ? [0, 1, 2, 3, 8, 9] : data.columns.map((_, j) => j)
  const table = useMemo(() => pick(data, columns), [data, columns])
  const [brush, setBrush] = useState<{ table: Table; b: PanelBrush } | null>(null)
  const current = brush?.table === table ? brush.b : null
  const selection = useMemo(
    () =>
      current
        ? table.rows.flatMap((r, i) =>
            r[current.x] >= current.xr[0] &&
            r[current.x] <= current.xr[1] &&
            r[current.y] >= current.yr[0] &&
            r[current.y] <= current.yr[1]
              ? [i]
              : [],
          )
        : undefined,
    [table, current],
  )
  const figureRef = useRef<Figure | null>(null)
  const build = useCallback(
    (fig: Figure) => {
      figureRef.current = fig
      return scatterMatrix(table, selection === undefined ? { figure: fig } : { figure: fig, selection })
    },
    [table, selection],
  )
  const toggle = (j: number) =>
    setPicked({
      which,
      columns: columns.includes(j)
        ? columns.filter((c) => c !== j)
        : columns.length < 8
          ? [...columns, j].sort((a, b) => a - b)
          : columns,
    })
  return (
    <FigureFrame
      width="fill"
      height="auto"
      id="pair-plot"
      title="Pair plot"
      purpose={PAIR_DATA[which].purpose}
      controls={
        <div className="flex w-full flex-col gap-2">
          <Select label="dataset" value={which} options={PAIR_OPTIONS} onChange={(v) => set({ which: v })} />
          {data.columns.length > 8 && (
            <div className="flex flex-wrap items-center gap-1 text-xs">
              <span className="mr-1 text-muted-foreground">features (up to 8)</span>
              {data.columns.map((c, j) => (
                <button
                  key={c}
                  type="button"
                  aria-pressed={columns.includes(j)}
                  onClick={() => toggle(j)}
                  className={
                    'rounded border px-1.5 py-0.5 font-mono ' +
                    (columns.includes(j) ? 'border-foreground bg-muted font-semibold' : 'border-border')
                  }
                >
                  {c}
                </button>
              ))}
            </div>
          )}
        </div>
      }
      readouts={[
        { label: 'rows', value: table.rows.length },
        { label: 'selected', value: selection === undefined ? 'all' : selection.length },
      ]}
      caption="Per-class histograms on the diagonal, scatters off it (omai-render scatterMatrix). Drag a rectangle in any scatter to select the rows inside it; they keep their colour in every panel and the rest fade. A click without a drag clears it."
    >
      {columns.length < 2 ? (
        <div className="py-6 text-center text-sm text-muted-foreground">Pick at least two features.</div>
      ) : (
        <div className="mx-auto w-full max-w-2xl">
          <ResponsiveChart
            aspect={1}
            build={build}
            overlay={() => (
              // The figure the chart was last built for, so the brush finds the panels where they are drawn.
              <MatrixBrush
                table={table}
                figure={figureRef.current}
                value={current}
                onChange={(b) => setBrush(b ? { table, b } : null)}
              />
            )}
          />
        </div>
      )}
    </FigureFrame>
  )
}

type ParallelKey = 'iris' | 'wide'
const PARALLEL_DATA: Record<ParallelKey, Choice> = {
  iris: {
    label: 'Iris (4 measurements)',
    make: () => IRIS,
    purpose:
      'Each Iris flower as one line across its four measurements: the setosa lines run low on the petal axes and high on sepal width, apart from the other two species.',
  },
  wide: PAIR_DATA.wide,
}
const PARALLEL_OPTIONS = (Object.keys(PARALLEL_DATA) as ParallelKey[]).map((value) => ({
  value,
  label: PARALLEL_DATA[value].label,
}))

/**
 * Andrews curves (Andrews 1972) of standardised rows: f(t) = z₁/√2 + z₂ sin t + z₃ cos t + z₄ sin 2t + …, on a grid of t
 * in [−π, π].
 */
function andrewsCurves(rows: readonly (readonly number[])[], ts: readonly number[]): number[][] {
  const d = rows[0]?.length ?? 0
  const z = Array.from({ length: d }, (_, j) => Array.from(toFlat(zscore(rows.map((r) => r[j])))))
  return rows.map((_, i) =>
    ts.map((t) => {
      let f = (z[0]?.[i] ?? 0) / Math.SQRT2
      for (let j = 1; j < d; j++) {
        const h = Math.ceil(j / 2)
        f += (z[j]?.[i] ?? 0) * (j % 2 === 1 ? Math.sin(h * t) : Math.cos(h * t))
      }
      return f
    }),
  )
}

const TS = Array.from({ length: 121 }, (_, k) => -Math.PI + (2 * Math.PI * k) / 120)

export function ParallelCoordinatesSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ which: 'wide' as ParallelKey })
  const which = values.which
  const data = useMemo(() => PARALLEL_DATA[which].make(), [which])
  const [brushes, setBrushes] = useState<{ data: Table; brush: AxisBrush } | null>(null)
  const brush = brushes?.data === data ? brushes.brush : {}
  const [orders, setOrders] = useState<{ data: Table; order: readonly string[]; inverted: readonly string[] } | null>(
    null,
  )
  const order = orders?.data === data ? orders.order : data.columns
  const inverted = orders?.data === data ? orders.inverted : []
  const kept = useMemo(() => (Object.keys(brush).length === 0 ? null : brushRows(data, brush)), [data, brush])
  const onEvents = useMemo(
    () => ({
      axisareaselected: (event: unknown) =>
        setBrushes((b) => ({ data, brush: brushFromAxisEvent(b?.data === data ? b.brush : {}, event) })),
    }),
    [data],
  )
  const buildParallel = useCallback(
    (fig: Figure) => parallelCoordinates(data, { figure: fig, brush, order, inverted, opacity: 0.35, width: 1 }),
    [data, brush, order, inverted],
  )

  const andrews = useMemo(() => {
    const curves = andrewsCurves(IRIS.rows, TS)
    const groups = IRIS.groups ?? []
    const names = IRIS.groupNames ?? {}
    return [0, 1, 2].map((g) => {
      const mine = curves.filter((_, i) => groups[i] === g)
      const mean = TS.map((_, k) => mine.reduce((s, c) => s + c[k], 0) / Math.max(1, mine.length))
      return {
        name: names[String(g)] ?? String(g),
        x: mine.flatMap(() => [...TS, Number.NaN]),
        y: mine.flatMap((c) => [...c, Number.NaN]),
        mean,
      }
    })
  }, [])
  const buildAndrews = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(andrews.map((a, g) => ({ x: a.x, y: a.y, colour: slot(t, g), width: 0.6, opacity: 0.3 }))),
          lines(andrews.map((a, g) => ({ name: `${a.name} mean`, x: TS, y: a.mean, colour: slot(t, g), width: 2.5 }))),
        ],
        { figure: fig, x: { label: 't', limits: [-Math.PI, Math.PI] }, y: { label: 'f(t)' } },
      ),
    [andrews, t],
  )

  return (
    <>
      <FigureFrame
        width="fill"
        height="auto"
        id="parallel-coordinates"
        title="Parallel coordinates"
        purpose={
          which === 'wide'
            ? 'Three classes that differ in x1–x4 only: the class colours pull apart on the first four axes and mix on the other twelve.'
            : PARALLEL_DATA[which].purpose
        }
        controls={
          <div className="flex w-full flex-col gap-2">
            <Select label="dataset" value={which} options={PARALLEL_OPTIONS} onChange={(v) => set({ which: v })} />
            <ColumnOrder
              label="axes"
              order={order}
              onOrder={(o) => setOrders({ data, order: o, inverted })}
              inverted={inverted}
              onInvert={(inv) => setOrders({ data, order, inverted: inv })}
            />
          </div>
        }
        readouts={[
          { label: 'rows', value: data.rows.length },
          { label: 'rows brushed', value: kept === null ? 'all' : kept.length },
        ]}
        caption={`${data.rows.length} rows in ${data.columns.length} features, one line per row coloured by class. Drag along an axis to brush an interval and follow a class across the others (drag again to replace it; click the axis outside it to clear). Drag a chip above to move its axis; its arrow flips the axis.`}
      >
        <ResponsiveChart aspect={720 / 360} narrowAspect={1.1} build={buildParallel} onEvents={onEvents} />
      </FigureFrame>
      <FigureFrame
        width="fill"
        height="auto"
        id="andrews-curves"
        title="Andrews curves"
        purpose="Each standardised row becomes the curve x₁/√2 + x₂ sin t + x₃ cos t + x₄ sin 2t; curves are as far apart (in L²) as the rows are, so the Iris species form separate bands, setosa most clearly."
        caption="Thin lines are rows (each column standardised with omai zscore); bold lines are class means."
      >
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={buildAndrews} />
      </FigureFrame>
    </>
  )
}
