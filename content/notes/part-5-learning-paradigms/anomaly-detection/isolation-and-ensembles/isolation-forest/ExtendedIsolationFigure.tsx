import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Select,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import { cutPolyline, fitForest, probeScore, scoreGrid, shapeData, treeCuts, type Pt, type Shape } from './iforest'

const SHAPES: { value: Shape; label: string }[] = [
  { value: 'blob', label: 'one blob' },
  { value: 'blobs', label: 'two blobs' },
  { value: 'sine', label: 'sine curve' },
]
const LIM = 4
const RANGE: [number, number] = [-LIM, LIM]
const AXIS = toFlat(linspace(-LIM, LIM, 41))
const SQUARE: Pt[] = [
  [-LIM, -LIM],
  [LIM, -LIM],
  [LIM, LIM],
  [-LIM, LIM],
]
const STEP = 0.05
const snap = (v: number) => Number((Math.round(Math.min(LIM, Math.max(-LIM, v)) / STEP) * STEP).toFixed(2))
const TITLES = ['axis-parallel cuts (isolation forest)', 'hyperplane cuts (extended isolation forest)']

/** Score maps of the standard and the extended isolation forest on the same data, with a probe read by both. */
export function ExtendedIsolationFigure() {
  const t = useTokens()
  const { values, set } = useParams({
    shape: 'blob' as Shape,
    nTrees: 100,
    psi: 256,
    seed: 1,
    showCuts: false as boolean,
    px: 4,
    py: 0,
  })

  const data = useMemo(() => shapeData(values.shape, values.seed), [values.shape, values.seed])
  const forests = useMemo(
    () =>
      [false, true].map((extended) =>
        fitForest(data, { nTrees: values.nTrees, psi: values.psi, seed: values.seed, extended }),
      ),
    [data, values.nTrees, values.psi, values.seed],
  )
  // The score maps are the slow layers: built once per forest, so dragging the probe does not repaint them. Each map
  // is coloured on its own range, so the shapes of the two maps can be compared.
  const surfaces = useMemo(
    () =>
      forests.map((f) => {
        const z = scoreGrid(f, AXIS, AXIS)
        const flat = z.flat()
        const lo = Math.min(...flat)
        const hi = Math.max(lo + 1e-6, ...flat)
        return {
          map: heatmap(z, { x: AXIS, y: AXIS, ramp: palette.sequential, range: [lo, hi], label: 'score s' }),
          cuts: cutPolyline(treeCuts(f.trees[0] ?? [], SQUARE)),
        }
      }),
    [forests],
  )
  const dataX = useMemo(() => data.map((p) => p[0]), [data])
  const dataY = useMemo(() => data.map((p) => p[1]), [data])

  const probe: Pt = [values.px, values.py]
  const scores = forests.map((f) => probeScore(f, probe))

  const panel = useCallback(
    (which: number) => (fig: Figure) => {
      const s = surfaces[which]
      return cartesian(
        [
          ...(s ? [s.map] : []),
          ...(s && values.showCuts ? [lines([{ x: s.cuts.x, y: s.cuts.y, colour: t.fg, width: 0.8 }])] : []),
          points([{ name: 'data', x: dataX, y: dataY, colour: t.tab0, size: 3 }]),
          points([{ x: [values.px], y: [values.py], symbol: 'none', labels: ['probe'], labelOffset: [8, -10] }]),
        ],
        {
          figure: fig,
          title: TITLES[which],
          aspect: 'equal',
          x: { label: 'x₁', limits: RANGE },
          y: { label: 'x₂', limits: RANGE },
        },
      )
    },
    [surfaces, values.showCuts, values.px, values.py, dataX, dataY, t],
  )

  const overlay = (
    <DraggablePoints
      points={[probe]}
      constrain={inBox(RANGE, RANGE)}
      onChange={(pts) => {
        const p = pts[0]
        if (p) set({ px: snap(p[0]), py: snap(p[1]) })
      }}
      colour={t.fg}
      labels={['probe']}
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Axis-parallel against hyperplane cuts"
      caption="The anomaly score s(x) of an isolation forest (left) and an extended isolation forest (right) fitted to the same 500 points; darker is more anomalous. Each map is coloured on its own range, so compare their shapes. Drag the probe on either map to read both scores. With one blob, the left map shows a cross of low scores along the lines x₁ = 0 and x₂ = 0: the probe at (4, 0) scores lower than a point at the same distance on the diagonal, (2.83, 2.83). The right map is close to circular. With two blobs, the bands through the blobs cross in the two empty corners and form ghost clusters of low score; with the sine curve, the left map scores one wide band that covers the empty space between peaks and troughs. Show the first tree's cuts to see why: the left tree cuts the plane into rectangles that reach far beyond the data, the right tree into polygons of every orientation."
      controls={
        <>
          <Select label="data" value={values.shape} options={SHAPES} onChange={(v) => set({ shape: v })} />
          <NumberField
            label="trees t"
            value={values.nTrees}
            onChange={(v) => set({ nTrees: v })}
            min={1}
            max={200}
            step={1}
            integer
            ladder={[1, 10, 100, 200]}
          />
          <NumberField
            label="subsample size ψ"
            value={values.psi}
            onChange={(v) => set({ psi: v })}
            min={4}
            max={500}
            step={4}
            integer
            ladder={[32, 64, 256]}
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={99}
            step={1}
            integer
            slider={false}
          />
          <Toggle label="first tree's cuts" value={values.showCuts} onChange={(v) => set({ showCuts: v })} />
        </>
      }
      readouts={[
        { label: 'probe score, axis-parallel', value: formatNumber(scores[0]?.score ?? 0) },
        { label: 'probe score, hyperplane', value: formatNumber(scores[1]?.score ?? 0) },
        { label: 'E[h], axis-parallel', value: formatNumber(scores[0]?.meanPath ?? 0) },
        { label: 'E[h], hyperplane', value: formatNumber(scores[1]?.meanPath ?? 0) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart square build={panel(0)} overlay={overlay} />
        <ResponsiveChart square build={panel(1)} overlay={overlay} />
      </div>
    </FigureFrame>
  )
}
