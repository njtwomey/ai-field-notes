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
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import {
  avgPathLength,
  clusteredData,
  cutPolyline,
  fitForest,
  probeScore,
  scoreGrid,
  treeCuts,
  type Pt,
} from './iforest'

const REGION = { x0: -3, x1: 8, y0: -3, y1: 7 }
const REGION_POLYGON: Pt[] = [
  [REGION.x0, REGION.y0],
  [REGION.x1, REGION.y0],
  [REGION.x1, REGION.y1],
  [REGION.x0, REGION.y1],
]
const X_RANGE: [number, number] = [REGION.x0, REGION.x1]
const Y_RANGE: [number, number] = [REGION.y0, REGION.y1]
const GX = toFlat(linspace(REGION.x0, REGION.x1, 40))
const GY = toFlat(linspace(REGION.y0, REGION.y1, 36))
const STEP = 0.05
const snap = (v: number, lo: number, hi: number) =>
  Number((Math.round(Math.min(hi, Math.max(lo, v)) / STEP) * STEP).toFixed(2))

/** Two Gaussian clusters of different spread and a dozen points scattered uniformly over the plane. */
const POINTS: Pt[] = clusteredData()
const DATA_X = POINTS.map((p) => p[0])
const DATA_Y = POINTS.map((p) => p[1])

export function IsolationForestFigure() {
  const t = useTokens()
  const { values, set } = useParams({ nTrees: 100, psi: 256, seed: 1, px: 2.5, py: -1.5 })

  const forest = useMemo(
    () => fitForest(POINTS, { nTrees: values.nTrees, psi: values.psi, seed: values.seed, extended: false }),
    [values.nTrees, values.psi, values.seed],
  )
  // The score map is the slow layer: built once per forest, so dragging the probe does not repaint it.
  const surface = useMemo(
    () =>
      heatmap(scoreGrid(forest, GX, GY), {
        x: GX,
        y: GY,
        ramp: palette.sequential,
        range: [0.35, 0.8],
        label: 'score s',
      }),
    [forest],
  )
  const firstCuts = useMemo(() => cutPolyline(treeCuts(forest.trees[0] ?? [], REGION_POLYGON)), [forest])

  const probe: Pt = [values.px, values.py]
  const probed = probeScore(forest, probe)

  const buildScores = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          points([{ name: 'data', x: DATA_X, y: DATA_Y, colour: t.tab0, size: 4 }]),
          points([{ x: [values.px], y: [values.py], symbol: 'none', labels: ['probe'], labelOffset: [8, -10] }]),
        ],
        { figure: fig, x: { label: 'x₁', limits: X_RANGE }, y: { label: 'x₂', limits: Y_RANGE } },
      ),
    [surface, values.px, values.py, t],
  )
  const buildTree = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'data', x: DATA_X, y: DATA_Y, colour: t.tab0, size: 4 }]),
          lines([{ x: firstCuts.x, y: firstCuts.y, colour: t.fg, width: 1 }]),
        ],
        { figure: fig, x: { label: 'x₁', limits: X_RANGE }, y: { label: 'x₂', limits: Y_RANGE } },
      ),
    [firstCuts, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Isolation forest scores"
      caption="Left: the anomaly score s(x) = 2^(−E[h(x)]/c(ψ)) of a new point at each place; darker is more anomalous. Right: the cuts of the first tree, grown on its own random subsample of ψ of the 292 points and stopped at depth ⌈log₂ ψ⌉. Points in sparse regions sit in large cells that few cuts reach. Drag the probe to read its mean path length. One tree gives a blocky, noisy score; averaging a hundred smooths it. Lowering ψ to 32 changes the map little."
      controls={
        <>
          <NumberField
            label="trees t"
            value={values.nTrees}
            onChange={(v) => set({ nTrees: v })}
            min={1}
            max={200}
            step={1}
            integer
            slider={false}
          />
          <NumberField
            label="subsample size ψ"
            value={values.psi}
            onChange={(v) => set({ psi: v })}
            min={4}
            max={256}
            step={4}
            integer
            slider={false}
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={30}
            step={1}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'probe mean path length E[h]', value: formatNumber(probed.meanPath) },
        { label: 'c(ψ)', value: formatNumber(avgPathLength(forest.psi)) },
        { label: 'probe score s', value: formatNumber(probed.score) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          aspect={1}
          build={buildScores}
          overlay={
            <DraggablePoints
              points={[probe]}
              constrain={inBox(X_RANGE, Y_RANGE)}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ px: snap(p[0], REGION.x0, REGION.x1), py: snap(p[1], REGION.y0, REGION.y1) })
              }}
              colour={t.fg}
              labels={['probe']}
            />
          }
        />
        <ResponsiveChart aspect={1} build={buildTree} />
      </div>
    </FigureFrame>
  )
}
