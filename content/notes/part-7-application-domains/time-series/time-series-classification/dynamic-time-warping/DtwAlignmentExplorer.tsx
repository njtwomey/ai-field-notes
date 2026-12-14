import { useCallback, useEffect, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, segments } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, usePlayback, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { dtw, dtwAlgorithm, dtwAlignment, lbKeogh, lbKim } from 'omai-engine/signal'
import { maximumFilter, minimumFilter } from 'omai-engine/signal/image'
import { linspace, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')
const range = (a: number, b: number) => Array.from({ length: b - a }, (_, i) => a + i)

type Cost = 'squared' | 'absolute'

/** A DTW alignment: the distance, the warping path and the accumulated cost table (row-major n × n) after each row. */
type Alignment = { distance: number; path: (readonly [number, number])[]; tables: Float64Array[] }

/**
 * The banded DTW alignment of x and y, row by row (symmetric1 steps). The absolute cost |a − b| is the engine's
 * Euclidean local cost in one dimension; the squared cost (a − b)² reports the distance √D.
 */
function alignment(x: number[], y: number[], w: number, cost: Cost): Alignment {
  const steps = iterate(
    dtwAlgorithm(x, y, { stepPattern: 'symmetric1', window: w, cost: cost === 'squared' ? 'squared' : 'euclidean' }),
    { maxSteps: x.length + 1 },
  )
  // The state fills its table in place: copy it at each row as the iteration reaches it, not after it has finished.
  const tables: Float64Array[] = []
  let last: Parameters<typeof dtwAlignment>[0] | undefined
  for (const s of steps) {
    tables.push(Float64Array.from(s.state.g))
    last = s.state
  }
  if (last === undefined) throw new Error('dtw: the iteration yielded no state')
  const r = dtwAlignment(last)
  return { distance: r.distance, path: r.index1.map((i, k) => [i, r.index2[k]] as const), tables }
}

/** The distance with no warping (band 0): Euclidean for the squared cost, the L₁ distance for the absolute cost. */
const unwarped = (x: number[], y: number[], cost: Cost) =>
  dtw(x, y, { stepPattern: 'symmetric1', window: 0, cost: cost === 'squared' ? 'squared' : 'euclidean' }).distance

const COST_OPTIONS: { value: Cost; label: string }[] = [
  { value: 'squared', label: 'squared Euclidean ($L_2^2$)' },
  { value: 'absolute', label: 'absolute difference ($L_1$)' },
]

export function DtwAlignmentExplorer() {
  const t = useTokens()
  const [n, setN] = useState(50)
  const [warp, setWarp] = useState(1.6)
  const [windowWidth, setWindowWidth] = useState(8)
  const [cost, setCost] = useState<Cost>('squared')

  const w = Math.min(windowWidth, n)

  // Two versions of one shape: y runs through it at a nonlinearly warped pace, t ↦ t^warp
  const grid = useMemo(() => Array.from(toFlat(linspace(0, 1, n))), [n])
  const x = useMemo(
    () => grid.map((u) => Math.sin(2 * Math.PI * 1.5 * u) + 0.5 * Math.sin(2 * Math.PI * 4 * u)),
    [grid],
  )
  const yv = useMemo(
    () => grid.map((u) => u ** warp).map((u) => Math.sin(2 * Math.PI * 1.5 * u) + 0.5 * Math.sin(2 * Math.PI * 4 * u)),
    [grid, warp],
  )

  const result = useMemo(() => alignment(x, yv, w, cost), [x, yv, w, cost])

  // The table fills one row per frame; a new length starts again from the empty table.
  const playback = usePlayback(result.tables.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [n, pause, seek])
  const at = Math.min(playback.frame, result.tables.length - 1)
  const table = result.tables[at]
  const complete = at === result.tables.length - 1

  const top = useMemo(
    () => Math.log10(1 + Math.max(...Array.from(result.tables[result.tables.length - 1]).filter(Number.isFinite))),
    [result],
  )
  const surface = useMemo(() => {
    const z = Array.from({ length: n }, (_, i) =>
      Array.from(table.subarray(i * n, (i + 1) * n), (v) => (Number.isFinite(v) ? Math.log10(1 + v) : NaN)),
    )
    const idx = range(0, n)
    return heatmap(z, {
      x: idx,
      y: idx,
      smooth: 'cells',
      ramp: palette.sequential,
      range: [0, top],
      label: '$\\log_{10}(1 + D)$',
    })
  }, [table, n, top])

  const euclid = useMemo(() => unwarped(x, yv, cost), [x, yv, cost])
  // The band envelope of y: the running maximum and minimum over |k − i| ≤ w (clipped at the ends).
  const env = useMemo(
    () => ({
      upper: Array.from(toFlat(maximumFilter(yv, 2 * w + 1, { mode: 'nearest' }))),
      lower: Array.from(toFlat(minimumFilter(yv, 2 * w + 1, { mode: 'nearest' }))),
    }),
    [yv, w],
  )
  // LB_Keogh: the engine's for the squared cost; for the absolute cost, the summed absolute excursions outside the envelope.
  const keogh =
    cost === 'squared'
      ? lbKeogh(x, yv, w)
      : x.reduce((s, v, i) => s + (v > env.upper[i] ? v - env.upper[i] : v < env.lower[i] ? env.lower[i] - v : 0), 0)

  const buildTable = useCallback(
    (fig: Figure) => {
      const idx = range(0, n)
      return cartesian(
        [
          surface,
          lines([
            {
              name: 'band edges',
              x: [...idx.map((i) => Math.max(0, i - w)), NaN, ...idx.map((i) => Math.min(n - 1, i + w))],
              y: [...idx, NaN, ...idx],
              colour: t.fg,
              dash: 'dashed',
              width: 1,
            },
            ...(complete
              ? [
                  {
                    name: 'warping path',
                    x: result.path.map((q) => q[1]),
                    y: result.path.map((q) => q[0]),
                    colour: t.tab0,
                    width: 2.5,
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          adjustable: 'box',
          x: { label: '$j$ (index into $y$)', limits: [-0.5, n - 0.5] },
          y: { label: '$i$ (index into $x$)', limits: [-0.5, n - 0.5] },
        },
      )
    },
    [surface, n, w, complete, result.path, t],
  )

  const buildSeries = useCallback(
    (fig: Figure) => {
      const idx = range(0, n)
      const links = complete
        ? result.path.filter((_, k) => k % Math.max(1, Math.round(result.path.length / 40)) === 0)
        : []
      return cartesian(
        [
          lines([
            { name: '$x$', x: idx, y: x, colour: t.tab1 },
            { name: '$y$', x: idx, y: yv.map((v) => v - 3), colour: t.tab2 },
            { name: 'envelope of $y$ (upper)', x: idx, y: env.upper, colour: t.muted, dash: 'dashed', width: 1 },
            { name: 'envelope of $y$ (lower)', x: idx, y: env.lower, colour: t.muted, dash: 'dashed', width: 1 },
          ]),
          segments(
            links.map(([i, j]) => ({ from: [i, x[i]] as const, to: [j, yv[j] - 3] as const })),
            { name: 'matches', colour: t.fg, width: 1 },
          ),
        ],
        {
          figure: fig,
          x: { label: 'sample index', limits: [-0.5, n - 0.5] },
          y: { label: 'value ($y$ shifted down by 3)', limits: [-5, 2] },
        },
      )
    },
    [n, complete, result.path, x, yv, env, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Dynamic time warping with a Sakoe–Chiba band"
      purpose="DTW non-linearly aligns two versions of a time series by finding the minimal-cost monotonic path across the accumulated distance grid. The Sakoe–Chiba band limits how far the warping path can stray from the diagonal, accelerating DP and tightening lower bounds."
      playback={playback}
      controls={
        <>
          <NumberField
            label="Series length $n$"
            value={n}
            onChange={setN}
            min={20}
            max={100}
            step={10}
            integer
            ladder={[30, 50, 80]}
          />
          <NumberField
            label="Time warp exponent"
            value={warp}
            onChange={setWarp}
            min={0.5}
            max={3.0}
            step={0.1}
            ladder={[1.0, 1.6, 2.2]}
          />
          <NumberField
            label="Band half-width $w$"
            value={windowWidth}
            onChange={setWindowWidth}
            min={0}
            max={50}
            step={1}
            integer
            ladder={[0, 4, 8, 16]}
          />
          <Select label="Local cost" options={COST_OPTIONS} value={cost} onChange={setCost} />
          <div className="w-full">
            <Player controller={playback} stamp={(k) => `fill DP table: row ${k} of ${result.tables.length - 1}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'DTW distance', value: fmt(result.distance) },
        { label: 'Euclidean distance ($w = 0$)', value: fmt(euclid) },
        { label: 'LB_Keogh', value: fmt(keogh) },
        { label: 'LB_Kim', value: fmt(lbKim(x, yv)) },
        { label: 'Optimal path length', value: String(result.path.length) },
      ]}
      caption="Left: the accumulated cost table $\log_{10}(1 + D)$, constrained within the Sakoe–Chiba band $|i - j| \le w$ (dashed ink edges). Play to fill the table one row at a time; once it is full the optimal warping path (blue) appears. Right: the original series $x$ (top) and the nonlinearly warped series $y$ (offset downwards), with $y$'s envelope (dashed grey) used by LB_Keogh; when the table is full, ink segments join aligned points."
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildTable} />
        <ResponsiveChart className="min-w-0" aspect={1} build={buildSeries} />
      </div>
    </FigureFrame>
  )
}
