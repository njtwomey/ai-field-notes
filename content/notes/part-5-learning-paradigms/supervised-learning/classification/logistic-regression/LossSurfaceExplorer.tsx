import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onCircle,
  onGrid,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import type { Tokens } from 'omai-render/theme'
import { formatNumber } from 'omai-render/theme'
import { explorerData } from './datasets'
import { accuracyAt, gradient, loss, problemOf, type Vec } from './logistic'

const penalty = (lambda: number, a: number, b: number) => 0.5 * lambda * (a * a + b * b)
const snap = (v: number) => Number((Math.round(v / 0.1) * 0.1).toFixed(1))

/** Boundary w1·x1 + w2·x2 = 0 across the plotted x-range, or undefined when it is vertical. */
function boundary(w1: number, w2: number): number[] | undefined {
  return Math.abs(w2) > 1e-6 ? [-4, 4].map((x1) => (-w1 * x1) / w2) : undefined
}

/** A labelled arrow, drawn with `vectorField` and a label at its tip. */
type Arrow = { from: Vec; to: Vec; colour: string; label?: string }

const arrowLayers = (arrows: readonly Arrow[]) => [
  ...arrows.map((a) =>
    vectorField([{ from: a.from, to: a.to, magnitude: 1 }], { colour: a.colour, head: 10, width: 2 }),
  ),
  ...arrows
    .filter((a) => a.label !== undefined)
    .map((a) =>
      points([
        {
          x: [a.to[0]],
          y: [a.to[1]],
          labels: [a.label ?? ''],
          symbol: 'none',
          labelColour: a.colour,
          labelOffset: [6, -10],
        },
      ]),
    ),
]

/** Data points by class, in palette slots 0 and 1. */
const classPoints = (t: Tokens, d: { x: number[]; y: number[]; group: number[] }) =>
  points(
    [0, 1].map((c) => ({
      name: `y = ${c}`,
      x: d.x.filter((_, i) => d.group[i] === c),
      y: d.y.filter((_, i) => d.group[i] === c),
      colour: c === 1 ? t.tab1 : t.tab0,
    })),
  )

/**
 * The data and the unregularised surface come from `explorerData` (engine blobs and cross-entropy, computed once).
 * The L2 term, the current point and the regularised minimum are added here.
 */
export function LossSurfaceExplorer() {
  const t = useTokens()
  const data = useMemo(() => explorerData(), [])
  const { values: state, set } = useParams({ w1Param: -2, w2Param: 2.5, lambda: 0 })
  const w1 = state.w1Param
  const w2 = state.w2Param

  // Regularised surface and its minimum on the grid. Recomputed only when λ changes.
  const surface = useMemo(() => {
    const { axis, z } = data.surface
    const total = z.map((row, i) => row.map((v, j) => v + penalty(state.lambda, axis[j], axis[i])))
    let best = { i: 0, j: 0 }
    total.forEach((row, i) =>
      row.forEach((v, j) => {
        if (v < total[best.i][best.j]) best = { i, j }
      }),
    )
    return { z: total, minimum: [axis[best.j], axis[best.i]] as [number, number] }
  }, [data, state.lambda])
  const raster = useMemo(
    () =>
      heatmap(surface.z, {
        x: data.surface.axis,
        y: data.surface.axis,
        ramp: palette.sequential,
        range: [0, 3],
        label: 'loss',
      }),
    [surface, data],
  )

  // The unpenalised problem: the readouts and arrows show the cross-entropy and the penalty separately.
  const problem = useMemo(() => problemOf(data.data, 0), [data])
  const stats = useMemo(() => {
    const w: Vec = [w1, w2]
    return {
      crossEntropy: loss(problem, w),
      reg: penalty(state.lambda, w1, w2),
      accuracy: accuracyAt(problem, w),
      // ∇ cross-entropy, from autodiff; ∇ penalty = λw is added in the arrows and readout.
      grad: gradient(problem, w),
    }
  }, [problem, w1, w2, state.lambda])

  // ∇ₓ(w·x) = w, so w is normal to the boundary and points toward y = 1. Drawn at unit length so the arrow shows
  // direction only; ‖w‖ is in the readout. It starts at the origin because the bias is fixed at 0.
  const norm = Math.hypot(w1, w2)
  const tip = useMemo((): Vec => (norm < 1e-9 ? [1, 0] : [w1 / norm, w2 / norm]), [w1, w2, norm])

  const buildSurface = useCallback(
    (fig: Figure) => {
      // Negative gradients at w: the step that gradient descent with η = 1 would take, split into the part from the
      // cross-entropy and the part from the penalty. Slots start at 1 because slot 0 is the heatmap's own hue.
      const [g1, g2] = stats.grad
      const from: Vec = [w1, w2]
      const descent: Arrow[] = [{ from, to: [w1 - g1, w2 - g2], colour: t.tab1, label: '−∇ cross-entropy' }]
      if (state.lambda > 0) {
        descent.push({
          from,
          to: [w1 - state.lambda * w1, w2 - state.lambda * w2],
          colour: t.tab2,
          label: '−∇ penalty',
        })
        descent.push({
          from,
          to: [w1 - g1 - state.lambda * w1, w2 - g2 - state.lambda * w2],
          colour: t.fg,
          label: '−∇ total',
        })
      }
      return cartesian(
        [
          raster,
          points([
            {
              name: 'minimum',
              x: [surface.minimum[0]],
              y: [surface.minimum[1]],
              colour: t.fg,
              symbol: 'diamond',
              size: 16,
            },
          ]),
          ...arrowLayers(descent),
        ],
        { figure: fig, x: { label: 'w₁', limits: [-4, 4] }, y: { label: 'w₂', limits: [-4, 4] } },
      )
    },
    [raster, surface, stats, w1, w2, state.lambda, t],
  )

  const buildData = useCallback(
    (fig: Figure) => {
      const chosen = boundary(w1, w2)
      const optimal = boundary(...surface.minimum)
      return cartesian(
        [
          classPoints(t, data.data),
          lines([
            ...(chosen ? [{ name: 'your boundary', x: [-4, 4], y: chosen, colour: t.tab3 }] : []),
            ...(optimal ? [{ name: 'minimum', x: [-4, 4], y: optimal, colour: t.tab4, dash: 'dashed' as const }] : []),
          ]),
          // Coloured as class y = 1 (scatter slot 1), the class it points toward.
          ...(norm < 1e-9 ? [] : arrowLayers([{ from: [0, 0], to: tip, colour: t.tab1 }])),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁', limits: [-4, 4] }, y: { label: 'x₂', limits: [-4, 4] } },
      )
    },
    [data, surface, w1, w2, norm, tip, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Loss surface and decision boundary"
      caption="Left: mean cross-entropy plus the L2 penalty (λ/2)‖w‖² for every (w₁, w₂), bias fixed at 0. The diamond marks the minimum. The arrows at w are the negative gradients, the step gradient descent with η = 1 would take: from the cross-entropy, from the penalty (pointing at the origin), and their sum. At the minimum the first two are equal and opposite, so the sum vanishes. Right: the data, the boundary for your weights and the boundary at the minimum. The arrow is the unit normal w/‖w‖, coloured as class y = 1, toward which it points. The length ‖w‖, in the readout, sets how sharply P(y = 1) changes across the boundary. Drag the dot on the loss surface to move w, or drag the arrow tip to turn the boundary at fixed ‖w‖. Raise λ and the minimum moves toward the origin: a smaller ‖w‖, a softer boundary."
      controls={
        <>
          <NumberField
            label="w₁"
            value={w1}
            onChange={(v) => set({ w1Param: v })}
            min={-4}
            max={4}
            step={0.1}
            slider={false}
          />
          <NumberField
            label="w₂"
            value={w2}
            onChange={(v) => set({ w2Param: v })}
            min={-4}
            max={4}
            step={0.1}
            slider={false}
          />
          <NumberField
            label="L2 penalty λ"
            value={state.lambda}
            onChange={(v) => set({ lambda: v })}
            min={0}
            max={1}
            step={0.01}
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'cross-entropy', value: formatNumber(stats.crossEntropy) },
        { label: 'penalty', value: formatNumber(stats.reg) },
        { label: 'total', value: formatNumber(stats.crossEntropy + stats.reg) },
        {
          label: '‖∇ total‖',
          value: formatNumber(Math.hypot(stats.grad[0] + state.lambda * w1, stats.grad[1] + state.lambda * w2)),
        },
        { label: '‖w‖', value: formatNumber(norm) },
        { label: 'accuracy', value: `${(stats.accuracy * 100).toFixed(1)}%` },
        { label: 'minimum at', value: `(${surface.minimum.map((v) => formatNumber(v)).join(', ')})` },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 340}
          narrowAspect={360 / 340}
          build={buildSurface}
          overlay={
            <DraggablePoints
              points={[[w1, w2]]}
              constrain={chain(onGrid(0.1), inBox([-4, 4], [-4, 4]))}
              colour={t.fg}
              labels={['w']}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ w1Param: snap(p[0]), w2Param: snap(p[1]) })
              }}
            />
          }
        />
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildData}
          overlay={
            <DraggablePoints
              points={[tip]}
              constrain={onCircle([0, 0], 1)}
              colour={t.tab1}
              labels={['direction of w']}
              onChange={(pts) => {
                const p = pts[0]
                if (!p || Math.hypot(p[0], p[1]) < 1e-9) return
                const angle = Math.atan2(p[1], p[0])
                const r = norm || 1
                set({ w1Param: r * Math.cos(angle), w2Param: r * Math.sin(angle) })
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
