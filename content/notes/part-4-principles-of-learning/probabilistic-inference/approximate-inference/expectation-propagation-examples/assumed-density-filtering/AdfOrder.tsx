import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  ep1d,
  grid,
  logNormalCdf,
  normalLogPdf,
  normalPdf,
  normaliseOnGrid,
  probitTilted,
  toMoments,
  toNat,
} from '../_shared/ep'

const XS = grid(-5, 6, 441)
const X_RANGE: [number, number] = [-5, 6]
/** A dragged threshold snapped to the field's 0.05 step. */
const snap = (v: number) => Number((Math.round(v / 0.05) * 0.05).toFixed(2))
const PRIOR = { mean: 0, variance: 4 }
const SWEEPS = 5
/** Player frames per site update; mean and variance are interpolated in between. */
const PER = 20
const FRAMES = 2 * SWEEPS * PER + 1

/**
 * Two censored readings of θ absorbed in both orders. The first two updates of EP are assumed density filtering; later
 * updates revisit each site and remove the dependence on order.
 */
export function AdfOrder() {
  const { values: state, set } = useParams({ above: 2, below: 0 })
  // The updates are the same for every pair of readings, so dragging a threshold keeps the frame.
  const playback = usePlayback(FRAMES, { fps: 60 })
  const u = playback.frame / PER
  const step = Math.round(u)
  const t = useTokens()

  const runs = useMemo(() => {
    // Factor 0: the reading θ + noise exceeded `above`. Factor 1: it fell below `below`. Unit noise variance.
    const facs: [number, number][] = [
      [1, state.above],
      [-1, state.below],
    ]
    const tilted = (i: number, c: { mean: number; variance: number }) =>
      probitTilted(c.mean, c.variance, facs[i][0], facs[i][1], 1)
    const run = (order: number[]) => ep1d(toNat(PRIOR), 2, tilted, { sweeps: SWEEPS, order })
    const exact = normaliseOnGrid(
      XS,
      XS.map(
        (x) =>
          normalLogPdf(x, PRIOR.mean, PRIOR.variance) + facs.reduce((s, [y, c]) => s + logNormalCdf(y * (x - c)), 0),
      ),
    )
    return { ab: run([0, 1]), ba: run([1, 0]), exact }
  }, [state.above, state.below])

  // The highest density any step reaches, held across the steps; the axis runs 35% above it so the two handles'
  // labels at the top sit clear of the peaks.
  const top = useMemo(() => {
    const peak = (v: number) => 1 / Math.sqrt(2 * Math.PI * v)
    const qs = [...runs.ab, ...runs.ba].map((st) => toMoments(st.q).variance)
    return 1.35 * Math.max(peak(PRIOR.variance), ...runs.exact.density, ...qs.map(peak))
  }, [runs])
  const after = (steps: typeof runs.ab, k: number) => (k === 0 ? PRIOR : toMoments(steps[k - 1].q))
  const at = (steps: typeof runs.ab) => {
    const k = Math.floor(u)
    const a = after(steps, k)
    const b = after(steps, Math.min(2 * SWEEPS, k + 1))
    return { mean: a.mean + (u - k) * (b.mean - a.mean), variance: a.variance + (u - k) * (b.variance - a.variance) }
  }
  const qa = at(runs.ab)
  const qb = at(runs.ba)
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'prior', x: XS, y: XS.map((x) => normalPdf(x, PRIOR.mean, PRIOR.variance)), colour: t.muted },
            { name: 'exact posterior', x: XS, y: runs.exact.density, colour: t.fg },
            { name: '"above" first', x: XS, y: XS.map((x) => normalPdf(x, qa.mean, qa.variance)), colour: t.tab0 },
            {
              name: '"below" first',
              x: XS,
              y: XS.map((x) => normalPdf(x, qb.mean, qb.variance)),
              colour: t.tab1,
              dash: 'dashed',
            },
          ]),
        ],
        { figure: fig, x: { label: '$\\theta$', limits: X_RANGE }, y: { label: 'density', limits: [0, top] } },
      ),
    [runs.exact.density, qa, qb, top, t],
  )
  const phase =
    step === 0
      ? 'prior'
      : step <= 2
        ? `ADF (first pass), update ${step}`
        : `EP sweep ${Math.ceil(step / 2)}, update ${step}`

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Assumed density filtering depends on order; EP does not"
      playback={playback}
      controls={
        <>
          <NumberField
            label="reading above"
            value={state.above}
            onChange={(v) => set({ above: v })}
            min={-2}
            max={5}
            step={0.05}
          />
          <NumberField
            label="reading below"
            value={state.below}
            onChange={(v) => set({ below: v })}
            min={-3}
            max={4}
            step={0.05}
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `update ${Math.round(f / PER)} of ${2 * SWEEPS}`} />
          </div>
        </>
      }
      caption="Prior $\theta \sim \Gauss(0, 4)$ (grey). Two readings of $\theta$ plus $\Gauss(0, 1)$ noise: one above a threshold, one below another. The ink curve is the exact posterior. The other two curves are the Gaussian approximation as the site updates play, absorbing the “above” reading first (blue) or the “below” reading first (orange, dashed). Update 2 ends the single ADF pass, where the orders disagree. Later updates are EP revisiting each site; both orders reach the same Gaussian. Drag either threshold."
      readouts={[
        { label: 'phase', value: phase },
        { label: 'above first: mean, var', value: `${formatNumber(qa.mean)}, ${formatNumber(qa.variance)}` },
        { label: 'below first: mean, var', value: `${formatNumber(qb.mean)}, ${formatNumber(qb.variance)}` },
        { label: 'exact: mean, var', value: `${formatNumber(runs.exact.mean)}, ${formatNumber(runs.exact.variance)}` },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        build={build}
        overlay={
          <>
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={state.above}
              onChange={(v) => set({ above: snap(v) })}
              min={-2}
              max={5}
              step={0.05}
              label="reading above"
            />
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={state.below}
              onChange={(v) => set({ below: snap(v) })}
              min={-3}
              max={4}
              step={0.05}
              label="reading below"
            />
          </>
        }
      />
    </FigureFrame>
  )
}
