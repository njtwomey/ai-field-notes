import { useCallback, useMemo, useState } from 'react'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, mean, tensor, toArray, toFlat } from 'omai-engine/tensor'
import { band, cartesian, contours, heatmap, lines, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  Toggle,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ascentPath, BUMPS, bump, density2, gradient, grid, slot, type Vec2 } from './plot/data'

const X = grid(-3.5, 3.5, 71)
const LEVELS = [0.2, 0.4, 0.6, 0.8]

type Scale = 'sequential' | 'diverging' | 'categorical'

/** The bump density on the grid: as it is, centred on its mean, and by dominant bump (NaN where every bump is faint). */
const FIELDS = (() => {
  const dens = X.map((yv) => X.map((xv) => density2(xv, yv)))
  const centre = item(mean(tensor(dens)))
  const diverging = dens.map((row) => row.map((v) => v - centre))
  return {
    sequential: dens,
    diverging,
    bound: Math.max(...diverging.flat().map(Math.abs)),
    categorical: X.map((yv) =>
      X.map((xv) => {
        const v = BUMPS.map((b) => bump(b, xv, yv))
        const top = Math.max(...v)
        return top < 0.05 ? Number.NaN : v.indexOf(top)
      }),
    ),
  }
})()

/** A heatmap with every overlay: contours, a gradient-ascent path from a draggable start, its gradient and a scale choice. */
export function HeatmapFigure() {
  const t = useTokens()
  const [scale, setScale] = useState<Scale>('sequential')
  const [showContours, setShowContours] = useState(true)
  const [start, setStart] = useState<Vec2>([2.2, 2.4])
  const [rate, setRate] = useState(0.6)
  // The raster is its own layer, memoised apart from the moving overlays, so a drag does not repaint it.
  const surface = useMemo(
    () =>
      scale === 'sequential'
        ? heatmap(FIELDS.sequential, { x: X, y: X, ramp: 'blues', label: 'density', opacity: 0.9 })
        : scale === 'diverging'
          ? heatmap(FIELDS.diverging, {
              x: X,
              y: X,
              ramp: 'rdbu',
              centre: 0,
              range: [-FIELDS.bound, FIELDS.bound],
              label: 'density − mean',
              opacity: 0.9,
            })
          : heatmap(FIELDS.categorical, {
              x: X,
              y: X,
              smooth: 'cells',
              ramp: [t.tab0, t.tab1, t.tab2],
              range: [0, 2],
              colourBar: false,
              opacity: 0.9,
            }),
    [scale, t],
  )
  const levels = useMemo(() => contours(FIELDS.sequential, { x: X, y: X, levels: LEVELS, colour: t.fg, width: 1 }), [t])
  const path = useMemo(() => ascentPath(start, rate, 40), [start, rate])
  const g = useMemo(() => gradient(...start), [start])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          ...(showContours ? [levels] : []),
          lines([{ name: 'gradient ascent', x: path.x, y: path.y, colour: t.tab3, markers: true, width: 2 }]),
          vectorField([{ from: start, to: [start[0] + g[0], start[1] + g[1]], magnitude: 1 }], {
            colour: t.fg,
            head: 8,
            width: 2,
          }),
        ],
        { figure: fig, x: { label: 'x₁', limits: [-3.5, 3.5] }, y: { label: 'x₂', limits: [-3.5, 3.5] } },
      ),
    [surface, levels, showContours, path, start, g, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Heatmap with overlays, contours and a draggable start"
      purpose="A mixture of three bumps on a 71 × 71 grid, as a density (sequential), centred (diverging) or by dominant bump (categorical)."
      controls={
        <>
          <Select
            label="scale"
            value={scale}
            onChange={setScale}
            options={[
              { value: 'sequential', label: 'sequential: density' },
              { value: 'diverging', label: 'diverging: density − mean' },
              { value: 'categorical', label: 'categorical: dominant bump' },
            ]}
          />
          <NumberField label="step size" value={rate} onChange={setRate} min={0.05} max={2} />
          <Toggle label="contours" value={showContours} onChange={setShowContours} />
        </>
      }
      readouts={[
        { label: 'density at start', value: formatNumber(density2(...start)) },
        { label: 'density at end', value: formatNumber(density2(path.x[40] ?? 0, path.y[40] ?? 0)) },
      ]}
      caption="Drag the start point anywhere on the grid: the path (40 fixed-rate steps of omai-engine's gradient descent on the negative density) and the gradient arrow (by autodiff) follow, while the memoised heatmap layer is reused. In the categorical scale the three bump colours are the first three palette slots; cells where every bump is faint are blank."
    >
      <ResponsiveChart
        aspect={720 / 400}
        narrowAspect={1}
        build={build}
        overlay={
          <DraggablePoints
            points={[start]}
            onChange={(p) => {
              const q = p[0]
              if (q) setStart([q[0], q[1]])
            }}
            constrain={inBox([-3.5, 3.5], [-3.5, 3.5])}
            colour={t.fg}
            labels={['start']}
          />
        }
      />
    </FigureFrame>
  )
}

const STEPS = 300
const STEP_AXIS = Array.from({ length: STEPS }, (_, i) => i)

/** A noisy descent of three weights, its loss and a step time, as a trace view would record them. */
const TRACE = (() => {
  const g = new Generator(keyFromPath(0, 'trace'))
  const noise = toArray(g.normal([STEPS, 3])) as number[][]
  const jitter = toFlat(g.normal([STEPS]))
  const w = [[2], [-1.5], [0.5]]
  const loss: number[] = []
  const ms: number[] = []
  for (let i = 0; i < STEPS; i++) {
    if (i > 0)
      w.forEach((wk, k) => {
        const prev = wk[i - 1] ?? 0
        wk.push(prev - 0.03 * (k + 1) * prev + 0.02 * (noise[i]?.[k] ?? 0))
      })
    loss.push(w.reduce((acc, wk, k) => acc + (k + 1) * (wk[i] ?? 0) ** 2, 0))
    ms.push(0.4 + 0.1 * Math.abs(jitter[i] ?? 0) + (i % 50 === 0 ? 1.2 : 0))
  }
  return { w, loss, ms }
})()

/**
 * A trace-like figure: three stacked panels in one hover group, each with the current step as a draggable line,
 * played by a Player. Hovering any panel moves the pointer in all three.
 */
export function LinkedFigure() {
  const t = useTokens()
  const pb = usePlayback(STEPS, { fps: 60 })
  const position = pb.frame
  const { seek } = pb
  const handle = (
    <DraggableLine
      axis="x"
      value={position}
      onChange={(x) => seek(Math.round(Math.min(Math.max(x, 0), STEPS - 1)))}
      min={0}
      max={STEPS - 1}
      step={1}
    />
  )
  const x = { label: 'step', limits: [0, STEPS - 1] as [number, number] }
  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'loss', x: STEP_AXIS, y: TRACE.loss, colour: t.tab0 }])], {
        figure: fig,
        tooltip: 'axis',
        x: { ...x, show: false },
        y: { label: 'loss', scale: 'log' },
      }),
    [t], // eslint-disable-line react-hooks/exhaustive-deps -- x is a constant
  )
  const buildWeights = useCallback(
    (fig: Figure) =>
      cartesian([lines(TRACE.w.map((y, k) => ({ name: `w${'₁₂₃'[k]}`, x: STEP_AXIS, y, colour: slot(t, k) })))], {
        figure: fig,
        tooltip: 'axis',
        x: { ...x, show: false },
        y: { label: 'w' },
      }),
    [t], // eslint-disable-line react-hooks/exhaustive-deps -- x is a constant
  )
  const buildTime = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: 'ms per step',
              x: STEP_AXIS,
              lower: STEP_AXIS.map(() => 0),
              upper: TRACE.ms,
              colour: t.tab4,
              opacity: 0.4,
              edges: true,
            },
          ]),
        ],
        { figure: fig, tooltip: 'axis', x, y: { label: 'ms' } },
      ),
    [t], // eslint-disable-line react-hooks/exhaustive-deps -- x is a constant
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Linked hover across panels"
      purpose="Loss, weights and step time of a noisy descent, as a trace view would show them."
      playback={pb}
      controls={
        <div className="w-full">
          <Player controller={pb} stamp={(f) => `step ${f}`} />
        </div>
      }
      readouts={[
        { label: 'step', value: position },
        { label: 'loss', value: formatNumber(TRACE.loss[position] ?? Number.NaN) },
      ]}
      caption="Hover any panel: the three charts share a group, so the pointer and tooltip move in all three. Drag the step line in any panel, or use the player, to move the current step. The panels share one step range and the upper two hide their step labels."
    >
      <div className="flex flex-col gap-1">
        <ResponsiveChart aspect={720 / 170} narrowAspect={2.4} build={buildLoss} group="kit-linked" overlay={handle} />
        <ResponsiveChart
          aspect={720 / 170}
          narrowAspect={2.4}
          build={buildWeights}
          group="kit-linked"
          overlay={handle}
        />
        <ResponsiveChart aspect={720 / 190} narrowAspect={2.2} build={buildTime} group="kit-linked" overlay={handle} />
      </div>
    </FigureFrame>
  )
}
