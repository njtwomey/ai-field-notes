import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { clutterExact, clutterLaplace, clutterVb, CLUTTER_VAR } from '../_shared/clutter'
import { grid, normalPdf, powerEp1d, toMoments, toNat, type Moments } from '../_shared/ep'
import { useHeldTop } from '../_shared/held'

const DATA = [-1.5, -1, 4, 4.5]
const W = 0.5
const SWEEPS = 40
const PLOT = grid(-12, 16, 281)
const X_RANGE: [number, number] = [-12, 16]
const MEAN_RANGE: [number, number] = [-8, 8]
const UPDATES = Array.from({ length: DATA.length * SWEEPS }, (_, k) => (k + 1) / DATA.length)
const logFactor = (i: number, t: number) =>
  Math.log((1 - W) * normalPdf(DATA[i], t, 1) + W * normalPdf(DATA[i], 0, CLUTTER_VAR))
const run = (damping: number, power: number) =>
  powerEp1d(toNat({ mean: 0, variance: 100 }), DATA.length, logFactor, { sweeps: SWEEPS, damping, power })
const means = (steps: ReturnType<typeof run>) => steps.map((s) => (s.q.tau > 0 ? s.q.nu / s.q.tau : NaN))
const density = (m: Moments) => PLOT.map((t) => (m.variance > 0 ? normalPdf(t, m.mean, m.variance) : 0))

// Fixed references: the undamped run, and the exact, Laplace and VB answers, do not depend on the controls.
const PLAIN = means(run(1, 1))
const EXACT = clutterExact(DATA, W)
const EXACT_PLOT = PLOT.map(
  (t) => EXACT.density[Math.round((t - EXACT.thetas[0]) / (EXACT.thetas[1] - EXACT.thetas[0]))],
)
const LAPLACE = clutterLaplace(DATA, W)
const VB = clutterVb(DATA, W)
const LAPLACE_PLOT = density(LAPLACE)
const VB_PLOT = density(VB)

/**
 * Clutter data in two groups make the posterior bimodal. Plain EP oscillates; damping or power EP settle it. Left: the
 * EP posterior mean after every site update. Right: the final Gaussian against the exact posterior, Laplace and VB.
 */
export function DampingPower() {
  const { values: state, set } = useParams({ damping: 0.5, power: 1 })
  const t = useTokens()

  const r = useMemo(() => {
    const steps = run(state.damping, state.power)
    const last = steps[steps.length - 1]
    const prev = steps[steps.length - 1 - DATA.length]
    const q = toMoments(last.q)
    const moved = Math.abs(q.mean - toMoments(prev.q).mean)
    return { trace: means(steps), q, moved, skipped: steps.filter((s) => !s.ok).length }
  }, [state.damping, state.power])

  const epPlot = useMemo(() => density(r.q), [r.q])
  const densityRange = useHeldTop([...EXACT_PLOT, ...epPlot, ...LAPLACE_PLOT, ...VB_PLOT])

  const buildTrace = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'plain EP', x: UPDATES, y: PLAIN, colour: t.muted },
            { name: 'chosen settings', x: UPDATES, y: r.trace, colour: t.tab0 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'sweep', limits: [0, SWEEPS] },
          y: { label: 'EP mean of $\\theta$', limits: MEAN_RANGE },
        },
      ),
    [r.trace, t],
  )
  const buildFits = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'exact', x: PLOT, y: EXACT_PLOT, colour: t.fg },
            { name: 'EP (chosen settings)', x: PLOT, y: epPlot, colour: t.tab0 },
            { name: 'Laplace', x: PLOT, y: LAPLACE_PLOT, colour: t.tab1, dash: 'dashed' },
            { name: 'VB', x: PLOT, y: VB_PLOT, colour: t.tab2, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: '$\\theta$', limits: X_RANGE }, y: { label: 'density', limits: densityRange } },
      ),
    [epPlot, densityRange, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Oscillation, damping and power EP"
      controls={
        <>
          <NumberField
            label="damping (1 = none)"
            value={state.damping}
            onChange={(v) => set({ damping: v })}
            min={0.1}
            max={1}
            step={0.05}
          />
          <NumberField
            label="power $\alpha$ (1 = ordinary EP)"
            value={state.power}
            onChange={(v) => set({ power: v })}
            min={0.1}
            max={1}
            step={0.05}
          />
        </>
      }
      caption="Clutter problem with $w = 0.5$ and data $-1.5$, $-1$, 4 and 4.5: two groups, so the exact posterior has two modes. Left: EP's posterior mean after each site update, for 40 sweeps. Plain EP (grey) swings between the modes and never settles; the chosen settings are in blue. Damping mixes each new site with the old one; power EP updates only a fraction of each site. Either makes the sweeps converge. Right: the final EP Gaussian (blue) covers both modes of the exact posterior (ink), where Laplace (orange, dashed) and VB (green, dashed) sit on one."
      readouts={[
        { label: 'final EP mean, var', value: `${formatNumber(r.q.mean)}, ${formatNumber(r.q.variance)}` },
        { label: 'change over last sweep', value: formatNumber(r.moved) },
        { label: 'skipped updates', value: r.skipped },
        { label: 'exact mean, var', value: `${formatNumber(EXACT.mean)}, ${formatNumber(EXACT.variance)}` },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={360 / 280} build={buildTrace} />
        <ResponsiveChart aspect={360 / 280} build={buildFits} />
      </div>
    </FigureFrame>
  )
}
