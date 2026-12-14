import { useCallback, useMemo, useState } from 'react'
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
import { grid } from '../_shared/gaussian'
import { epBpm, maxMarginDirection, posteriorGrid, type Labelled, type Vec2 } from '../_shared/bpm'

const START: Labelled[] = [
  { x: [1.0, 2.0], y: 1 },
  { x: [2.0, 0.8], y: 1 },
  { x: [0.4, 2.6], y: 1 },
  { x: [-1.5, -0.5], y: -1 },
  { x: [-0.3, -1.8], y: -1 },
  { x: [1.6, -1.2], y: -1 },
]
const WS = grid(-3, 3, 61)
const angle = (a: Vec2, b: Vec2) =>
  (Math.acos(
    Math.max(-1, Math.min(1, (a[0] * b[0] + a[1] * b[1]) / (Math.hypot(a[0], a[1]) * Math.hypot(b[0], b[1])))),
  ) *
    180) /
  Math.PI
/** A boundary through the origin perpendicular to w, clipped to the plot. */
const boundary = (w: Vec2, r = 3): { x: number[]; y: number[] } => {
  const n = Math.hypot(w[0], w[1]) || 1
  const d: Vec2 = [-w[1] / n, w[0] / n]
  return { x: [-r * d[0] * 1.5, r * d[0] * 1.5], y: [-r * d[1] * 1.5, r * d[1] * 1.5] }
}

/** Data space and weight space side by side: the Bayes point against the maximum-margin direction. */
export function VersionSpace() {
  const t = useTokens()
  const [data, setData] = useState(START)
  const { values, set } = useParams({ beta: 0.2 })

  const { ep, exact, svm, z } = useMemo(() => {
    const g = posteriorGrid(data, values.beta, WS)
    return { ep: epBpm(data, values.beta, 30), exact: g.mean, svm: maxMarginDirection(data), z: g.z }
  }, [data, values.beta])

  const surface = useMemo(() => heatmap(z, { x: WS, y: WS, ramp: palette.sequential, label: 'density' }), [z])

  const buildData = useCallback(
    (fig: Figure) => {
      const bp = boundary(ep.mean)
      const sv = boundary(svm.w)
      const pos = data.filter((d) => d.y > 0)
      const neg = data.filter((d) => d.y <= 0)
      return cartesian(
        [
          lines([
            { name: 'Bayes point boundary (EP)', x: bp.x, y: bp.y, colour: t.fg, width: 2 },
            { name: 'maximum-margin boundary', x: sv.x, y: sv.y, colour: t.tab2, width: 2, dash: 'dashed' },
          ]),
          points([
            ...(pos.length > 0
              ? [{ name: 'class $+1$', x: pos.map((d) => d.x[0]), y: pos.map((d) => d.x[1]), colour: t.tab0 }]
              : []),
            ...(neg.length > 0
              ? [
                  {
                    name: 'class $-1$',
                    x: neg.map((d) => d.x[0]),
                    y: neg.map((d) => d.x[1]),
                    colour: t.tab1,
                    symbol: 'rect',
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-3, 3] },
          y: { label: '$x_2$', limits: [-3, 3] },
        },
      )
    },
    [data, ep, svm, t],
  )

  const buildWeights = useCallback(
    (fig: Figure) => {
      const n = Math.hypot(ep.mean[0], ep.mean[1]) || 1
      return cartesian(
        [
          surface,
          lines([
            { name: 'maximum-margin direction', x: [0, svm.w[0] * n], y: [0, svm.w[1] * n], colour: t.tab2, width: 2 },
          ]),
          points([
            {
              name: 'EP mean (Bayes point)',
              x: [ep.mean[0]],
              y: [ep.mean[1]],
              colour: t.fg,
              symbol: 'diamond',
              size: 12,
            },
            { name: 'exact posterior mean', x: [exact[0]], y: [exact[1]], colour: t.tab1, size: 8 },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          adjustable: 'box',
          x: { label: '$w_1$', limits: [-3, 3] },
          y: { label: '$w_2$', limits: [-3, 3] },
        },
      )
    },
    [surface, ep, exact, svm, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The Bayes point and the maximum-margin classifier"
      caption="Left: six labelled points (class $+1$ blue, class $-1$ orange squares) and two linear boundaries through the origin, the Bayes point's (ink) and the maximum-margin one (green, dashed). Drag any point. Right: the posterior over the weight vector $w = (w_1, w_2)$ under a $\Gauss(0, \Imat)$ prior and probit likelihoods with noise $\beta$, shaded by its unnormalised density; it is concentrated on the version space, the wedge of weights that classify every point correctly. The Bayes point is the posterior mean, found here by expectation propagation (ink diamond) and checked against the exact mean on the grid (orange circle); the green line is the maximum-margin direction. The dashed line on the left is the boundary with the largest distance to the nearest point, found by a search over directions; it depends only on the points nearest the boundary, while the Bayes point averages over the whole wedge, so the two differ when the wedge is lopsided. A negative margin means no boundary through the origin separates the points."
      controls={
        <NumberField
          label="label noise $\beta$"
          value={values.beta}
          onChange={(v) => set({ beta: v })}
          min={0.05}
          max={1.5}
          step={0.05}
          format={(v) => v.toFixed(2)}
        />
      }
      readouts={[
        { label: 'EP vs exact mean, angle', value: `${formatNumber(angle(ep.mean, exact))}°` },
        { label: 'Bayes point vs max margin, angle', value: `${formatNumber(angle(ep.mean, svm.w))}°` },
        { label: 'margin', value: formatNumber(svm.margin) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildData}
          overlay={
            <DraggablePoints
              points={data.map((d) => d.x)}
              constrain={inBox([-2.9, 2.9], [-2.9, 2.9])}
              onChange={(pts) =>
                setData((old) =>
                  old.map((o, j) => {
                    const p = pts[j]
                    return p ? { ...o, x: [clamp(p[0]), clamp(p[1])] as Vec2 } : o
                  }),
                )
              }
              colour={(i) => ((data[i]?.y ?? 1) > 0 ? t.tab0 : t.tab1)}
              labels={data.map((_, i) => `point ${i + 1}`)}
            />
          }
        />
        <ResponsiveChart className="min-w-0" square build={buildWeights} />
      </div>
    </FigureFrame>
  )
}

const clamp = (v: number) => Math.max(-2.9, Math.min(2.9, v))
