import { useCallback, useMemo, useState } from 'react'
import { logNormal } from 'omai-engine/dists'
import { linspace, toFlat } from 'omai-engine/tensor'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const ACTUAL = 100
const FORECASTS = toFlat(linspace(0, 300, 301))
const Y = toFlat(linspace(0.01, 4, 400))
const APE = FORECASTS.map((v) => (100 * Math.abs(ACTUAL - v)) / ACTUAL)
const SAPE = FORECASTS.map((v) => (200 * Math.abs(ACTUAL - v)) / (ACTUAL + v))

/** The top of a y axis that only grows (aifn `hold: 'union'` on an axis starting at 0). */
function useHeldTop(peak: number): number {
  const [held, setHeld] = useState(peak)
  if (peak > held) setHeld(peak)
  return Math.max(held, peak)
}

/** Absolute and symmetric percentage errors against the forecast, and where MAPE puts the best forecast. */
export function PercentageAsymmetry() {
  const tk = useTokens()
  const { values, set } = useParams({ forecast: 150, sigma: 0.5 })
  const f = values.forecast
  const s = values.sigma
  const ape = (100 * Math.abs(ACTUAL - f)) / ACTUAL
  const sape = (200 * Math.abs(ACTUAL - f)) / (ACTUAL + f)

  // Lognormal target with μ = 0: mean e^{σ²/2}, median 1, MAPE-optimal forecast e^{−σ²}.
  const density = useMemo(() => toFlat(logNormal(0, s).prob(Y)), [s])
  const peak = Math.max(...density)
  const top = useHeldTop(peak * 1.05)

  const buildErrors = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'absolute percentage error', x: FORECASTS, y: APE, colour: tk.tab0, width: 2 },
            { name: 'symmetric percentage error', x: FORECASTS, y: SAPE, colour: tk.tab1, width: 2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'forecast (actual = 100)', limits: [0, 300] },
          y: { label: 'error (%)', limits: [0, 210] },
        },
      ),
    [tk],
  )

  const buildDistribution = useCallback(
    (fig: Figure) => {
      const marks = [
        { name: 'mean (best for MSE)', at: Math.exp((s * s) / 2), colour: tk.tab2 },
        { name: 'median (best for MAE)', at: 1, colour: tk.tab3 },
        { name: 'best for MAPE', at: Math.exp(-s * s), colour: tk.tab4 },
      ]
      return cartesian(
        [
          lines([
            { name: 'density of the target', x: Y, y: density, colour: tk.muted, width: 1, opacity: 0.7, area: true },
            ...marks.map((m) => ({
              name: m.name,
              x: [m.at, m.at],
              y: [0, peak],
              colour: m.colour,
              width: 2,
              dash: 'dashed' as const,
            })),
          ]),
        ],
        { figure: fig, x: { label: 'target value', limits: [0, 4] }, y: { label: 'density', limits: [0, top] } },
      )
    },
    [s, density, peak, top, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Percentage errors are asymmetric"
      caption="Left: the actual value is 100. Drag the forecast. Absolute percentage error can reach at most 100% by forecasting too low, but grows without bound by forecasting too high. Symmetric percentage error is bounded at 200% either way, but for the same absolute miss it penalises a low forecast more than a high one. Right: for a right-skewed target, the forecast that minimises expected absolute percentage error lies below the median, which lies below the mean."
      controls={
        <>
          <NumberField
            label="forecast"
            value={f}
            onChange={(v) => set({ forecast: v })}
            min={0}
            max={300}
            step={1}
            integer
            slider={false}
            format={(v) => String(v)}
          />
          <NumberField
            label="skew of the target, σ of log"
            value={s}
            onChange={(v) => set({ sigma: v })}
            min={0.1}
            max={1}
            step={0.05}
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'absolute percentage error', value: `${formatNumber(ape)}%` },
        { label: 'symmetric percentage error', value: `${formatNumber(sape)}%` },
        { label: 'MAPE-optimal / median', value: formatNumber(Math.exp(-s * s)) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 300}
          narrowAspect={350 / 300}
          build={buildErrors}
          overlay={
            <DraggableLine
              axis="x"
              value={f}
              onChange={(x) => set({ forecast: Math.round(Math.min(300, Math.max(0, x))) })}
              min={0}
              max={300}
              step={1}
              label="forecast"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 300} narrowAspect={350 / 300} build={buildDistribution} />
      </div>
    </FigureFrame>
  )
}
