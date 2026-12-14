import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, Player, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { useKeptPlayback } from '../_shared/figure'
import { angularMomentumDensity, budget, massDensity, surfaceDensity } from './ring'

// The Player scrubs τ = 12νt/R₀² on a log scale: 20 frames per decade from 10⁻³ to 10³.
const FRAMES = 120
const LOG_TAU_MIN = -3
const LOG_TAU_MAX = 3
const tauAt = (k: number) => 10 ** (LOG_TAU_MIN + ((LOG_TAU_MAX - LOG_TAU_MIN) * k) / FRAMES)
const TAUS = Array.from({ length: FRAMES + 1 }, (_, k) => tauAt(k))
const frameOf = (tau: number) =>
  Math.min(FRAMES, Math.max(0, Math.round(((Math.log10(tau) - LOG_TAU_MIN) / (LOG_TAU_MAX - LOG_TAU_MIN)) * FRAMES)))

// Radius grids: linear for Σ near the ring, logarithmic for the mass and angular momentum per unit ln r. The log grid
// is refined on [0.8, 1.2], where the ring starts with a width of √(τ/2) ≈ 0.02 R₀.
const LINEAR = Array.from({ length: 401 }, (_, i) => (2.5 * i) / 400)
const LOGARITHMIC = [
  ...Array.from({ length: 401 }, (_, i) => 10 ** (-2 + (5 * i) / 400)).filter((x) => x < 0.8 || x > 1.2),
  ...Array.from({ length: 201 }, (_, i) => 0.8 + (0.4 * i) / 200),
].sort((a, b) => a - b)

const pct = (v: number) => `${(100 * v).toFixed(1)}%`
const fix = (v: number, d = 4) => v.toFixed(d)

export function SpreadingRing() {
  const t = useTokens()
  const { values, set } = useParams({ split: 1 })
  const split = values.split
  const playback = useKeptPlayback(FRAMES + 1)
  const frame = playback.frame
  const { seek } = playback
  const tau = TAUS[frame]

  // The whole history of the budget, by quadrature at every frame (about 50 ms).
  const series = useMemo(() => TAUS.map((t) => budget(t, split)), [split])
  const now = series[frame]

  const profile = useMemo(() => LINEAR.map((x) => surfaceDensity(x, tau)), [tau])
  const perLog = useMemo(
    () => ({
      mass: LOGARITHMIC.map((x) => x * massDensity(x, tau)),
      angular: LOGARITHMIC.map((x) => x * angularMomentumDensity(x, tau)),
    }),
    [tau],
  )
  const history = useMemo(
    () => ({
      inside: series.map((b) => b.massInside),
      outside: series.map((b) => b.massOutside),
      accreted: series.map((b) => b.accreted),
      angularOutside: series.map((b) => b.angularOutside),
    }),
    [series],
  )

  const disc = now.massInside + now.massOutside
  const angular = now.angularInside + now.angularOutside
  const peak = Math.max(...profile)
  const perPeak = Math.max(...perLog.mass, ...perLog.angular)

  const buildProfile = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$\\Sigma(r)$', x: LINEAR, y: profile, colour: t.tab0 },
            { name: 'initial radius', x: [1, 1], y: [0, peak], colour: t.muted, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'radius $r / R_0$', limits: [0, 2.5] },
          y: { label: 'surface density $\\Sigma / (m / \\pi R_0^2)$', limits: [0, peak * 1.05] },
        },
      ),
    [profile, peak, t],
  )
  const buildPerLog = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'mass, $dM/d \\ln r$', x: LOGARITHMIC, y: perLog.mass, colour: t.tab0 },
            { name: 'angular momentum, $dJ/d \\ln r$', x: LOGARITHMIC, y: perLog.angular, colour: t.tab1 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'radius $r / R_0$', scale: 'log', limits: [0.01, 1000] },
          y: { label: 'per unit $\\ln r$ (units $m$, $m\\sqrt{GMR_0}$)', limits: [0, perPeak * 1.05] },
        },
      ),
    [perLog, perPeak, t],
  )
  const buildHistory = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'mass inside $r_c$', x: TAUS, y: history.inside, colour: t.tab0 },
            { name: 'mass outside $r_c$', x: TAUS, y: history.outside, colour: t.tab0, dash: 'dashed' },
            { name: 'mass onto the centre', x: TAUS, y: history.accreted, colour: t.tab2 },
            { name: 'angular momentum outside $r_c$', x: TAUS, y: history.angularOutside, colour: t.tab1 },
          ]),
        ],
        {
          figure: fig,
          x: {
            label: 'viscous time $\\tau = 12\\nu t / R_0^2$',
            scale: 'log',
            limits: [10 ** LOG_TAU_MIN, 10 ** LOG_TAU_MAX],
          },
          y: { label: 'fraction of the total', limits: [0, 1] },
        },
      ),
    [history, t],
  )

  const splitLine = (
    <DraggableLine
      colour={t.tab3}
      axis="x"
      value={split}
      onChange={(v) => set({ split: v })}
      min={0.2}
      max={3}
      step={0.01}
      label="$r_c$"
    />
  )

  return (
    <FigureFrame
      readouts={[
        { label: '$\\tau = 12\\nu t / R_0^2$', value: tau.toPrecision(3), group: 'time' },
        { label: '$t$ in viscous times $R_0^2/\\nu$', value: (tau / 12).toPrecision(3), group: 'time' },
        { label: 'in the disc, $\\int 2\\pi R\\Sigma \\, dR$', value: fix(disc), group: 'mass (units $m$)' },
        {
          label: 'in the disc, closed form $P(1/4, 1/\\tau)$',
          value: fix(now.discClosedForm),
          group: 'mass (units $m$)',
        },
        { label: 'onto the centre, $\\int \\dot{M} \\, dt$', value: fix(now.accreted), group: 'mass (units $m$)' },
        { label: 'total', value: fix(disc + now.accreted, 6), group: 'mass (units $m$)' },
        { label: 'share of the mass', value: pct(now.massOutside), group: `beyond $r_c$ = ${split.toFixed(2)} $R_0$` },
        {
          label: 'share of the angular momentum',
          value: pct(now.angularOutside),
          group: `beyond $r_c$ = ${split.toFixed(2)} $R_0$`,
        },
        {
          label: 'total angular momentum (units $m\\sqrt{GMR_0}$)',
          value: fix(angular, 6),
          group: `beyond $r_c$ = ${split.toFixed(2)} $R_0$`,
        },
      ]}
      title="A spreading ring"
      purpose="A ring of gas in a Keplerian disc spreads under constant viscosity: the mass flows onto the centre while the angular momentum moves to ever larger radii in a shrinking share of the mass."
      width="fill"
      height="auto"
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-1">
          <span className="text-xs text-muted-foreground">viscous time τ</span>
          <Player controller={playback} stamp={(k) => `$\\tau$ = ${tauAt(k).toPrecision(3)}`} />
        </div>
      }
      caption="Top left: the surface density $\Sigma(r)$ at the current $\tau$, from the closed form. Top right: the mass and the angular momentum per unit $\ln r$ on a log radius axis; the area under each curve against $\ln r$ is the disc's total. Bottom: the history of the budget split at $r_c$, every value an integral of the closed form by adaptive Gauss–Kronrod quadrature. Drag the vertical $r_c$ line in either radius chart to move the split, and drag the $\tau$ line on the bottom chart to scrub time. The total mass stays 1 and the total angular momentum stays 1 at every $\tau$."
    >
      <div className="flex flex-col gap-3">
        <div className="grid gap-3 md:grid-cols-2">
          <ResponsiveChart className="min-w-0" aspect={360 / 260} build={buildProfile} overlay={splitLine} />
          <ResponsiveChart className="min-w-0" aspect={360 / 260} build={buildPerLog} overlay={splitLine} />
        </div>
        <ResponsiveChart
          aspect={720 / 240}
          narrowAspect={1.4}
          build={buildHistory}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={tau}
              onChange={(v) => seek(frameOf(v))}
              min={10 ** LOG_TAU_MIN}
              max={10 ** LOG_TAU_MAX}
              label="$\tau$"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
