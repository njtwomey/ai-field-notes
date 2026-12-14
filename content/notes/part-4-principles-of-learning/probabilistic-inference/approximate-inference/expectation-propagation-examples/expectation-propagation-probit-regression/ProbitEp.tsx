import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points as pointLayer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  onGrid,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Button } from '@/components/ui/button'
import { grid } from '../_shared/ep'
import { ellipse, epProbit, exactProbitGrid, laplaceProbit, predictive, type V2 } from '../_shared/probit'

const PRIOR_VAR = 4
const SWEEPS = 6
const INITIAL: V2[] = [
  [1, 0.5],
  [2, 1.5],
  [0.5, 2],
  [-1, -0.5],
  [-1.5, 0.5],
  [-0.5, -2],
  [0.8, -0.3],
]
const LABELS = [1, 1, 1, -1, -1, -1, -1]
// The prior's 2-sd circle (radius 4 about the origin) fits inside the weight panel.
const W1 = grid(-4.5, 5.5, 61)
const W2 = grid(-4.5, 6, 64)
const XG = grid(-3, 3, 41)
const CHOICES = INITIAL.map((_, i) => ({ value: String(i), label: `${i + 1}` }))
const UPDATES = INITIAL.length * SWEEPS
const DRAG = chain(onGrid(0.05), inBox([-2.9, 2.9], [-2.9, 2.9]))

/**
 * EP for 2-D probit regression, site by site. Left: the weight posterior (exact density, with the 2-sd ellipses of EP
 * and Laplace). Right: the data with EP's predictive probability and both decision boundaries.
 */
export function ProbitEp() {
  const [points, setPoints] = useState<V2[]>(INITIAL)
  const [labels, setLabels] = useState(LABELS)
  const { values: state, set } = useParams({ active: '6' as string })
  const t = useTokens()
  // Site updates made: the walk-through position. It counts updates, so it keeps its meaning when the data change.
  const walk = usePlayback(UPDATES + 1, { fps: 60 })
  const step = walk.frame

  const r = useMemo(() => {
    const logp = exactProbitGrid(points, labels, PRIOR_VAR, W1, W2)
    const top = Math.max(...logp.flat())
    return {
      exact: logp.map((row) => row.map((v) => Math.exp(v - top))),
      steps: epProbit(points, labels, PRIOR_VAR, SWEEPS),
      laplace: laplaceProbit(points, labels, PRIOR_VAR),
    }
  }, [points, labels])

  const current =
    step === 0 ? { mean: [0, 0] as V2, cov: [PRIOR_VAR, 0, PRIOR_VAR] as [number, number, number] } : r.steps[step - 1]
  const epEllipse = ellipse(current.mean, current.cov)
  const laEllipse = ellipse(r.laplace.mean, r.laplace.cov)
  // The shaded fields are memoised apart from the builds, so a drag repaints only what moved.
  const exactLayer = useMemo(
    () => heatmap(r.exact, { x: W1, y: W2, ramp: palette.sequential, range: [0, 1], label: 'density' }),
    [r.exact],
  )
  const probLayer = useMemo(
    () =>
      heatmap(
        XG.map((b) => XG.map((a) => predictive(current.mean, current.cov, [a, b]))),
        {
          x: XG,
          y: XG,
          ramp: [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
          centre: 0.5,
          range: [0, 1],
          label: '$p(y = +1)$',
        },
      ),
    [current.mean, current.cov, t.mode],
  )
  // Decision boundaries wᵀx = 0 through the origin, drawn across the plot.
  const boundary = (m: V2) => {
    const n = Math.hypot(m[0], m[1]) || 1
    const d: V2 = [-m[1] / n, m[0] / n]
    return { x: [-5 * d[0], 5 * d[0]], y: [-5 * d[1], 5 * d[1]] }
  }
  const idx = Number(state.active)
  const others = points.map((p, i) => ({ p, i })).filter(({ i }) => i !== idx)
  const negatives = others.filter(({ i }) => labels[i] < 0)
  const positives = others.filter(({ i }) => labels[i] > 0)
  const s = step === 0 ? null : r.steps[step - 1]
  const where = s ? `sweep ${s.sweep + 1}, site ${s.site + 1}${s.ok ? '' : ' (skipped)'}` : 'prior'

  const buildWeights = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          exactLayer,
          lines([
            { name: 'EP (2 sd)', x: epEllipse.x, y: epEllipse.y, colour: t.tab2 },
            { name: 'Laplace (2 sd)', x: laEllipse.x, y: laEllipse.y, colour: t.tab3 },
          ]),
          pointLayer([
            { name: 'EP mean', x: [current.mean[0]], y: [current.mean[1]], colour: t.tab2 },
            { name: 'Laplace mean', x: [r.laplace.mean[0]], y: [r.laplace.mean[1]], colour: t.tab3 },
          ]),
        ],
        { figure: fig, x: { label: '$w_1$', limits: [-4.5, 5.5] }, y: { label: '$w_2$', limits: [-4.5, 6] } },
      ),
    [exactLayer, epEllipse, laEllipse, current.mean, r.laplace.mean, t],
  )
  const buildData = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          probLayer,
          lines([
            { name: 'EP boundary', ...boundary(current.mean), colour: t.tab2 },
            { name: 'Laplace boundary', ...boundary(r.laplace.mean), colour: t.tab3 },
          ]),
          pointLayer([
            { name: '$y = -1$', x: negatives.map(({ p }) => p[0]), y: negatives.map(({ p }) => p[1]), colour: t.tab0 },
            {
              name: '$y = +1$',
              x: positives.map(({ p }) => p[0]),
              y: positives.map(({ p }) => p[1]),
              colour: t.tab1,
              symbol: 'rect',
            },
          ]),
        ],
        { figure: fig, x: { label: '$x_1$', limits: [-3, 3] }, y: { label: '$x_2$', limits: [-3, 3] } },
      ),
    [probLayer, current.mean, r.laplace.mean, negatives, positives, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="EP for probit regression, site by site"
      caption="Left: the exact posterior density of the weights (shaded, relative to its peak), with the 2-sd ellipses and means of EP after the chosen number of site updates (green) and of the Laplace approximation (amber). Press play to step through the site updates; at step 0 EP is still the prior. Right: the data ($y = -1$ blue, $y = +1$ orange squares), EP's predictive probability of $y = +1$ (shaded, 0.5 in the middle of the scale) and both decision boundaries $w^\top x = 0$. Choose a point, then drag it on the right-hand chart (the pink marker) or flip its label with the button."
      controls={
        <>
          <Select label="point to move" value={state.active} options={CHOICES} onChange={(v) => set({ active: v })} />
          <div className="w-full">
            <Player controller={walk} stamp={(k) => `${k} of ${UPDATES} site updates`} />
          </div>
          <Button variant="outline" size="sm" onClick={() => setLabels((ls) => ls.map((l, j) => (j === idx ? -l : l)))}>
            Flip label of point {idx + 1} (now {labels[idx] > 0 ? '+1' : '−1'})
          </Button>
          <Button
            variant="outline"
            size="sm"
            onClick={() => {
              setPoints(INITIAL)
              setLabels(LABELS)
            }}
          >
            Reset data
          </Button>
        </>
      }
      readouts={[
        { label: 'position', value: where },
        { label: 'EP mean', value: `(${formatNumber(current.mean[0])}, ${formatNumber(current.mean[1])})` },
        { label: 'Laplace mean', value: `(${formatNumber(r.laplace.mean[0])}, ${formatNumber(r.laplace.mean[1])})` },
        {
          label: `$p(y = +1)$ at point ${idx + 1}: EP, Laplace`,
          value: `${formatNumber(predictive(current.mean, current.cov, points[idx]))}, ${formatNumber(predictive(r.laplace.mean, r.laplace.cov, points[idx]))}`,
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={360 / 340} build={buildWeights} />
        <ResponsiveChart
          aspect={360 / 340}
          build={buildData}
          overlay={
            <DraggablePoints
              points={[points[idx]]}
              constrain={DRAG}
              labels={[`point ${idx + 1}`]}
              colour={t.tab4}
              onChange={(pts) => {
                const q = pts[0]
                if (q) setPoints((ps) => ps.map((p, j): V2 => (j === idx ? [q[0], q[1]] : p)))
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
