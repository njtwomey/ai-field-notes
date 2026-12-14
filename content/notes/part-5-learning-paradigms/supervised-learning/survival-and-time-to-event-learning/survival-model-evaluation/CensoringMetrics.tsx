import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { censoringSweep, HORIZONS, horizonCurves, RATES, TAU } from '../_shared/metrics'

const RATE_LIMITS: [number, number] = [0, 0.4]

/**
 * Harrell's and Uno's concordance of one risk score as censoring grows, beside the censoring-free target, and the
 * inverse-probability-weighted time-dependent AUC at the chosen censoring rate.
 */
export function CensoringMetrics() {
  const t = useTokens()
  const { values, set } = useParams({ rate: 0.2, n: 500, seed: 1 })
  const sweep = useMemo(() => censoringSweep(values.n, values.seed), [values.n, values.seed])
  const now = useMemo(() => horizonCurves(values.n, values.seed, values.rate), [values.n, values.seed, values.rate])
  // The sweep row nearest the chosen rate, for the readouts.
  const k = Math.min(RATES.length - 1, Math.max(0, Math.round(values.rate / 0.025)))
  const row = sweep.rows[k]

  const buildSweep = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: "Harrell's C", x: RATES, y: sweep.rows.map((r) => r.harrell), colour: t.tab0, width: 2.5 },
            {
              name: `Uno's C ($\\tau$ = ${TAU})`,
              x: RATES,
              y: sweep.rows.map((r) => r.uno),
              colour: t.tab1,
              width: 2.5,
            },
            {
              name: 'censoring-free target',
              x: RATES,
              y: RATES.map(() => sweep.target),
              colour: t.fg,
              dash: 'dashed',
              width: 1.5,
            },
          ]),
          points([
            { x: [RATES[k] ?? 0], y: [row?.harrell ?? 0], colour: t.tab0, symbol: 'diamond', size: 10 },
            { x: [RATES[k] ?? 0], y: [row?.uno ?? 0], colour: t.tab1, symbol: 'diamond', size: 10 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'censoring rate (per year)', limits: RATE_LIMITS },
          y: { label: 'concordance', limits: [0.5, 0.85] },
        },
      ),
    [sweep, k, row, t],
  )

  const buildHorizon = useCallback(
    (fig: Figure) => {
      const keep = now.auc.map((v) => Number.isFinite(v))
      return cartesian(
        [
          lines([
            {
              name: '$\\mathrm{AUC}(t)$ from censored data (weighted)',
              x: HORIZONS.filter((_, i) => keep[i]),
              y: now.auc.filter((_, i) => keep[i]),
              colour: t.tab2,
              width: 2.5,
            },
            {
              name: '$\\mathrm{AUC}(t)$ without censoring',
              x: HORIZONS,
              y: now.latentAuc,
              colour: t.fg,
              dash: 'dashed',
              width: 1.5,
            },
            { name: 'chance', x: [0, 8.5], y: [0.5, 0.5], colour: t.muted, width: 1 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'horizon $t$ (years)', limits: [0, 8.5] },
          y: { label: 'cumulative/dynamic AUC', limits: [0.3, 1] },
        },
      )
    },
    [now, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Concordance under rising censoring"
      caption={`${values.n} subjects of the crossing-hazards cohort (Weibull shape $\\exp(1.1 x_1)$, log hazard ratio $0.8 x_2$), scored by $r = -1.1 x_1 + 0.8 x_2$, a score that ranks early failures correctly and late ones the wrong way. Left: as exponential censoring removes more late follow-up, Harrell's C (blue) climbs because its comparable pairs shift to early times; Uno's C (orange), which weights each pair by the inverse squared probability of remaining uncensored and stops at $\\tau = ${TAU}$ years, stays near the value the same score has on the uncensored latent times (dashed ink); diamonds mark the chosen rate. Drag the vertical line to set the censoring rate. Right: the weighted cumulative/dynamic AUC at each horizon for that rate (green), against the same AUC without censoring (dashed ink) and chance (grey); past 5 years the score ranks worse than chance.`}
      controls={
        <>
          <NumberField
            label="censoring rate"
            value={values.rate}
            onChange={(v) => set({ rate: v })}
            min={RATE_LIMITS[0]}
            max={RATE_LIMITS[1]}
            step={0.025}
            ladder={[0, 0.1, 0.3]}
          />
          <NumberField
            label="subjects"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={100}
            max={1000}
            integer
            ladder={[200, 500, 1000]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'share censored', value: row ? formatNumber(row.censored, { digits: 2 }) : '…' },
        { label: "Harrell's C", value: row ? formatNumber(row.harrell, { digits: 3 }) : '…' },
        { label: "Uno's C", value: row ? formatNumber(row.uno, { digits: 3 }) : '…' },
        { label: 'target C', value: formatNumber(sweep.target, { digits: 3 }) },
        {
          label: 'integrated Brier of the true curves (weighted / uncensored)',
          value: `${formatNumber(now.ibs, { digits: 3 })} / ${formatNumber(now.latentIbs, { digits: 3 })}`,
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 280}
          build={buildSweep}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={values.rate}
              onChange={(v) =>
                set({ rate: Math.round(Math.min(RATE_LIMITS[1], Math.max(RATE_LIMITS[0], v)) * 40) / 40 })
              }
              min={RATE_LIMITS[0]}
              max={RATE_LIMITS[1]}
              step={0.025}
              label="censoring rate"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildHorizon} />
      </div>
    </FigureFrame>
  )
}
