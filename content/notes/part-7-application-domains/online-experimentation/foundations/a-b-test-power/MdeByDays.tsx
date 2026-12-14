import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { zeroRange } from '../../_shared/figure-helpers'
import { ndtri } from 'omai-engine/numerics/special'
import { item } from 'omai-engine/tensor'

const MAX_DAYS = 56
const K = item(ndtri(0.975)) + item(ndtri(0.8))

const percent = (v: number) => `${(100 * v).toFixed(2)}%`
const count = (v: number) => Math.round(v).toLocaleString('en-GB')

/**
 * Relative minimum detectable effect of a conversion-rate A/B test (α = 0.05 two-sided, power 0.8) against the number
 * of days it runs. A population of P users each visits on any day with probability π, so D = Pπ users visit per day
 * and U(d) = P(1 − (1 − π)^d) distinct users have been seen after d days. The dashed curve assumes every visitor is
 * new, U(d) = D·d.
 */
export function MdeByDays() {
  const t = useTokens()
  const { values, set } = useParams({ days: 14, p: 0.05, daily: 100, visit: 0.2, q: 0.5 })
  const { days, p, daily, visit, q } = values

  const r = useMemo(() => {
    const D = daily * 1000
    const P = D / visit
    const unique = (d: number) => P * (1 - Math.pow(1 - visit, d))
    // Relative MDE with N users in total, a share q of them treated: (z + z)·(σ/μ)/√(N q (1 − q)), σ² = p(1 − p).
    const cv = Math.sqrt((1 - p) / p)
    const mde = (n: number) => (K * cv) / Math.sqrt(n * q * (1 - q))
    const xs = Array.from({ length: MAX_DAYS }, (_, i) => i + 1)
    const returning = xs.map((d) => 100 * mde(unique(d)))
    const fresh = xs.map((d) => 100 * mde(D * d))
    return { xs, returning, fresh, unique, mde, D }
  }, [p, daily, visit, q])

  const users = r.unique(days)
  const mde = r.mde(users)

  const yRange = useHeldRange(zeroRange([...r.returning, ...r.fresh]))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'returning visitors', x: r.xs, y: r.returning, colour: t.tab0, width: 2 },
            { name: 'every visitor new', x: r.xs, y: r.fresh, colour: t.tab1, dash: 'dashed', width: 2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'days', limits: [1, MAX_DAYS] },
          y: { label: 'relative MDE (%)', limits: yRange },
        },
      ),
    [r, yRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Detectable lift against experiment duration"
      caption="Relative minimum detectable effect of a conversion-rate test at $\alpha = 0.05$ (two-sided) and 80% power, as the experiment runs. Each user visits on any given day with the chosen probability, so later days bring mostly returning users and the number of distinct users grows more slowly than the traffic. The dashed curve assumes every visitor is new, which gives the familiar $1/\sqrt{\text{days}}$ decline. The model holds each user's conversion probability fixed; in practice it rises with exposure. Drag the line labelled days, or use its slider."
      controls={
        <>
          <NumberField
            label="days"
            value={days}
            onChange={(v) => set({ days: v })}
            min={1}
            max={MAX_DAYS}
            step={1}
            integer
          />
          <NumberField
            label="baseline conversion"
            value={p}
            onChange={(v) => set({ p: v })}
            min={0.005}
            max={0.3}
            step={0.005}
          />
          <NumberField
            label="visitors per day (thousands)"
            value={daily}
            onChange={(v) => set({ daily: v })}
            min={5}
            max={500}
            step={5}
            integer
          />
          <NumberField
            label="daily visit probability $\pi$"
            value={visit}
            onChange={(v) => set({ visit: v })}
            min={0.02}
            max={1}
            step={0.01}
          />
          <NumberField
            label="share in treatment $q$"
            value={q}
            onChange={(v) => set({ q: v })}
            min={0.05}
            max={0.5}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'distinct users', value: count(users) },
        { label: 'relative MDE', value: percent(mde) },
        { label: 'absolute MDE', value: `${formatNumber(100 * mde * p)} pp` },
        { label: 'if every visitor were new', value: percent(r.mde(r.D * days)) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab2}
            axis="x"
            value={days}
            onChange={(x) => set({ days: Math.min(MAX_DAYS, Math.max(1, Math.round(x))) })}
            min={1}
            max={MAX_DAYS}
            step={1}
            label="days"
          />
        }
      />
    </FigureFrame>
  )
}
