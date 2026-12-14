import { useCallback, useMemo, useState } from 'react'
import { cartesian, type Curve, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  alongAxis,
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Button } from '@/components/ui/button'
import { clutterEp, clutterExact, clutterFactorAndSite, clutterLaplace, clutterVb } from '../_shared/clutter'
import { grid, normalPdf, toMoments, type Moments } from '../_shared/ep'
import { useHeldTop } from '../_shared/held'

const X_RANGE: [number, number] = [-6, 8]
const PLOT = grid(-6, 8, 281)
const INITIAL = [-2.5, 0.5, 1.5, 2, 3]
const SWEEPS = 10
const UPDATES = INITIAL.length * SWEEPS
const LABELS = INITIAL.map((_, i) => `x${i + 1}`)
const DRAG = chain(alongAxis('x', 0), inBox([-5.5, 7.5], [0, 0]))

/** Density on the plot grid; an improper Gaussian (EP can pass through one) is drawn as zero. */
const density = (m: Moments) => PLOT.map((t) => (m.variance > 0 ? normalPdf(t, m.mean, m.variance) : 0))

/**
 * EP on the clutter problem, one site update at a time, against the exact posterior, Laplace and mean-field VB. The lower
 * chart shows the update in progress: the exact factor, the cavity and the Gaussian site that replaces the factor.
 */
export function ClutterEp() {
  const [points, setPoints] = useState(INITIAL)
  const { values: state, set } = useParams({ w: 0.2, damping: 1 })
  const t = useTokens()
  const w = state.w
  const damping = state.damping
  // Site updates made: the walk-through position. It counts updates, so it keeps its meaning when the inputs change.
  const walk = usePlayback(UPDATES + 1, { fps: 60 })
  const step = walk.frame

  const r = useMemo(() => {
    const exact = clutterExact(points, w)
    // Plot the exact density on the plot grid by interpolating the wide grid, which is 0.04 apart.
    const h = exact.thetas[1] - exact.thetas[0]
    const exactPlot = PLOT.map((t) => exact.density[Math.round((t - exact.thetas[0]) / h)])
    return {
      exact,
      exactPlot,
      steps: clutterEp(points, w, SWEEPS, damping),
      laplace: clutterLaplace(points, w),
      vb: clutterVb(points, w),
    }
  }, [points, w, damping])

  const current = step === 0 ? null : r.steps[step - 1]
  const q: Moments = current ? toMoments(current.q) : { mean: 0, variance: 100 }
  const upper: Curve[] = [
    { name: 'exact', x: PLOT, y: r.exactPlot, colour: t.fg },
    { name: 'EP', x: PLOT, y: density(q), colour: t.tab0 },
    ...(Number.isFinite(r.laplace.variance)
      ? [{ name: 'Laplace', x: PLOT, y: density(r.laplace), colour: t.tab1, dash: 'dashed' as const }]
      : []),
    { name: 'VB', x: PLOT, y: density(r.vb), colour: t.tab2, dash: 'dashed' },
  ]

  let lower: Curve[] = []
  let site = '—'
  if (current?.ok && current.q.tau > 0) {
    const x = points[current.site]
    // The stored site is q_after / cavity; with damping this differs from the undamped projection of the tilted density.
    const next = toMoments(current.q)
    const fs = clutterFactorAndSite(x, w, PLOT, current.cavity, next, current.tilted.logZ)
    const top = Math.max(...fs.factor)
    const cav = PLOT.map((t) => normalPdf(t, current.cavity.mean, current.cavity.variance))
    const cavTop = Math.max(...cav)
    const tau = current.sites[current.site].tau
    site = `x = ${formatNumber(x)}, precision ${formatNumber(tau)}${tau < 0 ? ' (negative)' : ''}`
    lower = [
      { name: 'cavity (scaled)', x: PLOT, y: cav.map((c) => (c / cavTop) * top), colour: t.muted },
      { name: 'exact factor', x: PLOT, y: fs.factor, colour: t.fg },
      { name: 'site', x: PLOT, y: fs.site.map((s) => Math.min(s, 3 * top)), colour: t.tab0, dash: 'dashed' },
    ]
  } else if (current) site = 'skipped: cavity precision ≤ 0'

  const negative = current ? current.sites.filter((s) => s.tau < 0).length : 0
  const where = current ? `sweep ${current.sweep + 1}, site ${current.site + 1}` : 'prior'

  const yRange = useHeldTop(upper.flatMap((c) => c.y as number[]))
  const yRange2 = useHeldTop(lower.flatMap((c) => c.y as number[]))
  const buildUpper = useCallback(
    (fig: Figure) =>
      cartesian([lines(upper)], {
        figure: fig,
        x: { label: '$\\theta$', limits: X_RANGE },
        y: { label: 'density', limits: yRange },
      }),
    [upper, yRange],
  )
  const buildLower = useCallback(
    (fig: Figure) =>
      cartesian([lines(lower)], {
        figure: fig,
        x: { label: '$\\theta$', limits: X_RANGE },
        y: { label: 'factor value', limits: yRange2 },
      }),
    [lower, yRange2],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="EP on the clutter problem, one site at a time"
      caption="Top: the exact posterior of $\theta$ (ink), EP after the chosen number of site updates (blue), and the Laplace (orange, dashed) and variational (VB; green, dashed) Gaussians. The five data points sit on the axis; drag them. Press play to step through the site updates; at step 0 EP is still the prior. Bottom: the update just made, with the exact factor for that point (ink), the cavity (grey, scaled) and the Gaussian site that replaces the factor (blue, dashed). An outlier's site has negative precision and curves upward. The first sweep is assumed density filtering."
      controls={
        <>
          <NumberField
            label="clutter weight $w$"
            value={state.w}
            onChange={(v) => set({ w: v })}
            min={0.05}
            max={0.9}
            step={0.05}
          />
          <NumberField
            label="damping (1 = none)"
            value={state.damping}
            onChange={(v) => set({ damping: v })}
            min={0.1}
            max={1}
            step={0.05}
          />
          <div className="w-full">
            <Player controller={walk} stamp={(k) => `${k} of ${UPDATES} site updates`} />
          </div>
          <Button variant="outline" size="sm" onClick={() => setPoints(INITIAL)}>
            Reset points
          </Button>
        </>
      }
      readouts={[
        { label: 'position', value: where },
        { label: 'EP mean, var', value: `${formatNumber(q.mean)}, ${formatNumber(q.variance)}` },
        { label: 'exact mean, var', value: `${formatNumber(r.exact.mean)}, ${formatNumber(r.exact.variance)}` },
        { label: 'Laplace', value: `${formatNumber(r.laplace.mean)}, ${formatNumber(r.laplace.variance)}` },
        { label: 'VB', value: `${formatNumber(r.vb.mean)}, ${formatNumber(r.vb.variance)}` },
        { label: 'updated site', value: site },
        { label: 'negative sites', value: negative },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart
          aspect={720 / 280}
          build={buildUpper}
          overlay={
            <DraggablePoints
              points={points.map((x): [number, number] => [x, 0])}
              constrain={DRAG}
              labels={LABELS}
              colour={t.tab3}
              onChange={(pts) => setPoints(pts.map((p) => Math.round(p[0] * 20) / 20))}
            />
          }
        />
        {lower.length > 0 && <ResponsiveChart aspect={720 / 240} build={buildLower} />}
      </div>
    </FigureFrame>
  )
}
