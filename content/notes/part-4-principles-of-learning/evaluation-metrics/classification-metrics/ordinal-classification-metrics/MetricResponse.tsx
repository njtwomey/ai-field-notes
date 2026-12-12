import { useCallback, useMemo, useState } from 'react'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import { extentOf, niceRange, padRange, unionRange, type Figure, type Range } from 'omai-render/figure'
import {
  Choice,
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { MathText } from '@/components/content/MathText'
import { majorityTable, ordinalScores, shiftedTable } from './metrics'

type Prior = 'uniform' | 'skewed'
const PRIORS: Record<Prior, number[]> = {
  uniform: [0.2, 0.2, 0.2, 0.2, 0.2],
  skewed: [0.05, 0.15, 0.5, 0.2, 0.1],
}
const PRIOR_OPTIONS: { value: Prior; label: string }[] = [
  { value: 'uniform', label: 'uniform' },
  { value: 'skewed', label: 'skewed' },
]
const CLASSES = [1, 2, 3, 4, 5]
const DISTANCES = [1, 2, 3, 4]
const show = (v: number) => (Number.isFinite(v) ? formatNumber(v) : 'undefined')
const clampD = (v: number) => Math.min(4, Math.max(1, Math.round(v)))

/** A range that only grows while the figure is open (aifn `hold: 'union'`). */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}
const fitOf = (values: readonly number[]): Range => niceRange(padRange(extentOf(values) ?? [-1, 1], 0.05))

/**
 * Five ordered classes. A fraction of every class is predicted a fixed distance away; the chart shows how each metric
 * responds to that distance at a fixed error rate, and the heatmap shows the expected confusion matrix.
 */
export function MetricResponse() {
  const tk = useTokens()
  const { values, set } = useParams({ prior: 'uniform' as Prior, rate: 0.3, distance: 1, majority: false as boolean })
  const { prior, rate, distance, majority } = values

  const series = useMemo(() => {
    const rows = DISTANCES.map((d) => ordinalScores(shiftedTable(PRIORS[prior], rate, d)))
    return {
      accuracy: rows.map((r) => r.accuracy),
      qwk: rows.map((r) => r.quadraticKappa),
      tau: rows.map((r) => r.kendallTauB),
      mae: rows.map((r) => r.mae),
    }
  }, [prior, rate])
  const yRange = useHeldRange(
    fitOf([...series.accuracy, ...series.qwk, ...series.tau, ...series.mae].filter(Number.isFinite)),
  )

  const table = majority ? majorityTable(PRIORS[prior]) : shiftedTable(PRIORS[prior], rate, distance)
  const scores = ordinalScores(table)
  const shares = useMemo(() => table.map((row) => row.map((c) => c / 1000)), [table])

  const buildMetrics = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'accuracy', x: DISTANCES, y: series.accuracy, colour: tk.tab0, width: 2 },
            { name: 'quadratic weighted kappa', x: DISTANCES, y: series.qwk, colour: tk.tab1, width: 2 },
            { name: "Kendall's τ_b", x: DISTANCES, y: series.tau, colour: tk.tab2, width: 2 },
            { name: 'MAE', x: DISTANCES, y: series.mae, colour: tk.tab3, width: 2, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'error distance d', limits: [1, 4], ticks: { interval: 1 } },
          y: { label: 'metric', limits: yRange },
        },
      ),
    [series, yRange, tk],
  )

  const buildTable = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(shares, {
            x: CLASSES,
            y: CLASSES,
            smooth: 'cells',
            ramp: palette.sequential,
            range: [0, 0.5],
            label: 'share of items',
            cellText: (v, row, col) => `true ${row + 1}, predicted ${col + 1}: ${formatNumber(v)}`,
          }),
        ],
        {
          figure: fig,
          x: { label: 'predicted class', ticks: { interval: 1 } },
          y: { label: 'true class', ticks: { interval: 1 } },
        },
      ),
    [shares],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="How ordinal metrics respond to the size of an error"
      caption={
        <MathText text="Five ordered classes. A fraction of each class is predicted $d$ classes away (upwards if the scale allows, otherwise downwards). The chart holds that fraction fixed and varies $d$: accuracy does not move, MAE grows about linearly, and quadratic weighted kappa and Kendall's $\tau_b$ fall. The heatmap is the expected confusion matrix as shares of all items. The majority-class switch replaces the predictions with the most frequent class, which keeps accuracy respectable on skewed data and sets both kappas to zero. Drag $d$ along the chart." />
      }
      controls={
        <>
          <Choice label="class shares" value={prior} options={PRIOR_OPTIONS} onChange={(v) => set({ prior: v })} />
          <NumberField
            label="error rate"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0}
            max={1}
            step={0.01}
            slider={false}
          />
          <NumberField
            label="error distance d"
            value={distance}
            onChange={(v) => set({ distance: v })}
            min={1}
            max={4}
            step={1}
            integer
            slider={false}
          />
          <Toggle label="predict the majority class" value={majority} onChange={(v) => set({ majority: v })} />
        </>
      }
      readouts={[
        { label: 'accuracy', value: show(scores.accuracy) },
        { label: 'MAE', value: show(scores.mae) },
        { label: 'macro-MAE', value: show(scores.macroMae) },
        { label: 'linear κ_w', value: show(scores.linearKappa) },
        { label: 'QWK', value: show(scores.quadraticKappa) },
        { label: 'Kendall τ_b', value: show(scores.kendallTauB) },
        { label: 'Spearman ρ', value: show(scores.spearman) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 300}
          narrowAspect={350 / 300}
          build={buildMetrics}
          overlay={
            <DraggableLine
              axis="x"
              value={distance}
              onChange={(v) => set({ distance: clampD(v) })}
              min={1}
              max={4}
              step={1}
              label="d"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 300} narrowAspect={350 / 300} build={buildTable} />
      </div>
    </FigureFrame>
  )
}
