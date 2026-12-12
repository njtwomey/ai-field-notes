import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useTokens } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { cdist } from 'omai-engine/numerics/geometry'
import { Generator } from 'omai-engine/random'
import { argmin, eye, greater, item, toFlat, where } from 'omai-engine/tensor'

const N_PER_CLASS = 40
const RANGE: [number, number] = [-4, 4]
const CIRCLE = Array.from({ length: 121 }, (_, i) => (2 * Math.PI * i) / 120)
// The classes differ along the direction at 30°; the orthogonal direction carries large, uninformative spread.
const SIGNAL = 30
const toRad = (deg: number) => (deg * Math.PI) / 180

const DATA = (() => {
  const r = new Generator(7)
  const u: [number, number] = [Math.cos(toRad(SIGNAL)), Math.sin(toRad(SIGNAL))]
  const w: [number, number] = [-u[1], u[0]]
  const pts: { x: number; y: number; c: number }[] = []
  for (let c = 0; c < 2; c++) {
    for (let i = 0; i < N_PER_CLASS; i++) {
      const s = (c === 0 ? -0.6 : 0.6) + 0.3 * item(r.normal([]))
      const t = 1.4 * item(r.normal([]))
      pts.push({ x: s * u[0] + t * w[0], y: s * u[1] + t * w[1], c })
    }
  }
  return pts
})()

type Panel = { x: number[]; y: number[] }

/** The two classes as two point sets, in the palette's first two slots. */
const classes = (t: Tokens, p: Panel, opacity = 1) =>
  points(
    [0, 1].map((c) => ({
      name: c === 0 ? 'class A' : 'class B',
      x: p.x.filter((_, i) => DATA[i].c === c),
      y: p.y.filter((_, i) => DATA[i].c === c),
      colour: c === 0 ? t.tab0 : t.tab1,
      opacity,
    })),
  )

/**
 * A Mahalanobis metric M = LᵀL is Euclidean distance after the linear map L. Here L shrinks one direction (at angle θ)
 * by a factor s. The right panel shows the mapped points; the readout is leave-one-out 1-nearest-neighbour accuracy.
 */
export function MetricStretch() {
  const tk = useTokens()
  const [angle, setAngle] = useState(120)
  const [shrink, setShrink] = useState(1)
  const r = useMemo(() => {
    const th = toRad(angle)
    const v: [number, number] = [Math.cos(th), Math.sin(th)]
    // L = I − (1 − s) v vᵀ: scales the component along v by s and leaves the orthogonal component unchanged.
    const k = 1 - shrink
    const map = (x: number, y: number): [number, number] => {
      const p = v[0] * x + v[1] * y
      return [x - k * p * v[0], y - k * p * v[1]]
    }
    const mapped = DATA.map((d) => map(d.x, d.y))
    // Leave-one-out 1-NN: each point's nearest other point (squared Euclidean after L), the first on a tie.
    const n = mapped.length
    const nearest = toFlat(argmin(where(greater(eye(n), 0), Infinity, cdist(mapped, mapped, 'sqeuclidean')), 1))
    const correct = DATA.filter((d, i) => DATA[nearest[i]].c === d.c).length
    // The unit ball of d_M in the original space: points x with ‖Lx‖ = 1.
    const ball = CIRCLE.map((t): [number, number] => {
      const e: [number, number] = [Math.cos(t), Math.sin(t)]
      const [a, b] = map(e[0], e[1])
      const len = Math.hypot(a, b)
      return [e[0] / len, e[1] / len]
    })
    return {
      accuracy: correct / n,
      original: { x: DATA.map((d) => d.x), y: DATA.map((d) => d.y) },
      ball: { x: ball.map((p) => p[0]), y: ball.map((p) => p[1]) },
      transformed: { x: mapped.map((p) => p[0]), y: mapped.map((p) => p[1]) },
    }
  }, [angle, shrink])
  const buildOriginal = useCallback(
    (fig: Figure) =>
      cartesian([classes(tk, r.original), lines([{ name: 'unit ball of d_M', ...r.ball, colour: tk.fg }])], {
        figure: fig,
        aspect: 'equal',
        x: { label: 'x₁', limits: RANGE },
        y: { label: 'x₂', limits: RANGE },
      }),
    [r, tk],
  )
  const buildMapped = useCallback(
    (fig: Figure) =>
      cartesian([classes(tk, r.transformed)], {
        figure: fig,
        aspect: 'equal',
        x: { label: '(Lx)₁', limits: RANGE },
        y: { label: '(Lx)₂', limits: RANGE },
      }),
    [r, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A Mahalanobis metric is a linear map followed by Euclidean distance"
      caption="Two classes differ along the direction at 30°, and have large, irrelevant spread along the direction at 120°. The metric shrinks the direction at angle θ by the factor s. Left: the original points and the set of points at distance 1 from the origin under the learned metric, an ellipse. Right: the same points after the map L, where the metric is ordinary Euclidean distance. Shrinking the 120° direction makes nearest neighbours share a class; shrinking the 30° direction destroys the signal."
      controls={
        <>
          <NumberField
            label="direction θ (degrees)"
            value={angle}
            onChange={setAngle}
            min={0}
            max={180}
            step={5}
            format={(v) => v.toFixed(0)}
          />
          <NumberField
            label="shrink factor s"
            value={shrink}
            onChange={setShrink}
            min={0.05}
            max={1}
            step={0.05}
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'leave-one-out 1-NN accuracy', value: formatNumber(r.accuracy) },
        { label: 'eigenvalues of M', value: `1, ${formatNumber(shrink ** 2)}` },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildOriginal} />
        <ResponsiveChart className="min-w-0" square build={buildMapped} />
      </div>
    </FigureFrame>
  )
}
