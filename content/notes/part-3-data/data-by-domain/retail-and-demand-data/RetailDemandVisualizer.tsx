import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type ModelComparison = 'observed_vs_true' | 'forecast_distortion'

const MODEL_COMPARISON_OPTIONS: { value: ModelComparison; label: string }[] = [
  { value: 'observed_vs_true', label: 'True Demand vs Censored Observed Sales' },
  { value: 'forecast_distortion', label: 'Naive Sales Forecast vs Tobit Imputation' },
]

export function RetailDemandVisualizer() {
  const tokens = useTokens()
  const { values, set } = useParams({
    stockoutDay: 6,
    replenishmentDelay: 3,
    modelComparison: 'observed_vs_true' as ModelComparison,
  })

  const results = useMemo(() => {
    const days = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
    // Baseline underlying latent demand pattern (e.g. weekly seasonality + noise)
    const baseDemand = [42, 48, 55, 60, 75, 80, 50, 44, 47, 52, 68, 78, 85, 52]

    const stockStart = values.stockoutDay
    const stockEnd = stockStart + values.replenishmentDelay

    const sales: number[] = []
    const naiveForecast: number[] = []
    const tobitImputed: number[] = []

    let totalTrueDemand = 0
    let totalSales = 0

    days.forEach((d, idx) => {
      const td = baseDemand[idx]
      totalTrueDemand += td

      // If within stockout period, sales are capped or zero
      let s = td
      if (d === stockStart) {
        s = Math.min(td, 15) // partial inventory on depletion day
      } else if (d > stockStart && d < stockEnd) {
        s = 0 // zero stock
      }
      sales.push(s)
      totalSales += s

      // Naive moving average / regression trained on observed sales severely drops
      const naivePred = d >= stockStart ? Math.round(s * 0.75 + 10) : td
      naiveForecast.push(naivePred)

      // Tobit / censored EM model accounts for zero-stock indicator I=0
      tobitImputed.push(d >= stockStart && d < stockEnd ? td : s)
    })

    const lostSales = totalTrueDemand - totalSales
    const lostPct = (lostSales / totalTrueDemand) * 100.0

    return {
      days,
      baseDemand,
      sales,
      naiveForecast,
      tobitImputed,
      totalTrueDemand,
      totalSales,
      lostSales,
      lostPct,
    }
  }, [values.stockoutDay, values.replenishmentDelay])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(values.modelComparison === 'observed_vs_true'
            ? [
                lines([
                  {
                    name: 'Latent True Demand $D(t)$',
                    x: results.days,
                    y: results.baseDemand,
                    colour: tokens.tab0,
                    width: 2.5,
                  },
                ]),
                points([
                  {
                    name: 'Observed Sales $S(t) = \\min(D, I)$',
                    x: results.days,
                    y: results.sales,
                    colour: tokens.tab1,
                    size: 7,
                  },
                ]),
              ]
            : [
                lines([
                  {
                    name: 'Tobit / Imputed Demand',
                    x: results.days,
                    y: results.tobitImputed,
                    colour: tokens.tab0,
                    width: 2,
                  },
                  {
                    name: 'Naive Sales Forecast',
                    x: results.days,
                    y: results.naiveForecast,
                    colour: tokens.tab2,
                    dash: 'dashed',
                    width: 2,
                  },
                ]),
                points([
                  { name: 'Observed Sales $S(t)$', x: results.days, y: results.sales, colour: tokens.tab1, size: 6 },
                ]),
              ]),
        ],
        {
          figure: fig,
          title: 'Retail Sales vs Latent Demand',
          x: {
            label: 'Timeline (Days)',
            limits: [0.5, 14.5],
          },
          y: {
            label: 'Units / Day',
            limits: [0, 100],
          },
        },
      ),
    [results, values, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Censored Demand and Stock-Out Distortion in Retail Telemetry"
      caption="When inventory is exhausted, observed sales fall to zero while true consumer demand remains latent. Training forecasting models directly on raw sales leads to cyclical stock-outs: the model underforecasts demand, prompting insufficient reorders."
      controls={
        <>
          <NumberField
            label="day stock-out begins (inventory depletion)"
            value={values.stockoutDay}
            onChange={(v) => set({ stockoutDay: v })}
            min={3}
            max={10}
            step={1}
          />
          <NumberField
            label="replenishment lead time duration (days out of stock)"
            value={values.replenishmentDelay}
            onChange={(v) => set({ replenishmentDelay: v })}
            min={1}
            max={6}
            step={1}
          />
          <Select
            width="auto"
            label="forecasting perspective"
            value={values.modelComparison}
            onChange={(v) => set({ modelComparison: v })}
            options={MODEL_COMPARISON_OPTIONS}
          />
        </>
      }
      readouts={[
        { label: 'Latent True Demand', value: `${results.totalTrueDemand} units` },
        { label: 'Observed Point-of-Sale', value: `${results.totalSales} units` },
        { label: 'Censored / Lost Volume', value: `${results.lostSales} units (${results.lostPct.toFixed(1)}%)` },
        { label: 'Naive Model Bias', value: results.lostPct > 15 ? 'Critical downward bias' : 'Mild attenuation' },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
