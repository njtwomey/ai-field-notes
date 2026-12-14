import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import { auroc, averagePrecision, metricsAt } from '../_shared/binormal'

const LOG_PI = toFlat(linspace(-3, Math.log10(0.5), 70))
const LOG_MIN = -3
const LOG_MAX = -0.31
const snapLog = (v: number) => Number((Math.round(Math.min(LOG_MAX, Math.max(LOG_MIN, v)) / 0.01) * 0.01).toFixed(2))

/**
 * Every common metric for one fixed classifier (fixed score distributions, fixed threshold) as the prevalence varies.
 * Metrics built from rates within each true class stay flat; metrics that mix the classes move.
 */
export function MetricsVsPrevalence() {
  const tk = useTokens()
  const { values: state, set } = useParams({ d: 2, t: 1, logPi: -2 })

  const ap = useMemo(() => LOG_PI.map((lp) => averagePrecision(10 ** lp, state.d)), [state.d])

  const build = useCallback(
    (fig: Figure) => {
      const ms = LOG_PI.map((lp) => metricsAt(state.t, 10 ** lp, state.d))
      return cartesian(
        [
          lines([
            { name: 'accuracy', x: LOG_PI, y: ms.map((m) => m.accuracy), colour: tk.tab0 },
            { name: 'balanced accuracy', x: LOG_PI, y: ms.map((m) => m.balancedAccuracy), colour: tk.tab1 },
            { name: '$F_1$', x: LOG_PI, y: ms.map((m) => m.f1), colour: tk.tab2 },
            { name: 'MCC', x: LOG_PI, y: ms.map((m) => m.mcc), colour: tk.tab3 },
            { name: 'AUROC', x: LOG_PI, y: LOG_PI.map(() => auroc(state.d)), colour: tk.tab4 },
            { name: 'average precision', x: LOG_PI, y: ap, colour: tk.tab5 },
            {
              name: 'random ranking AP ($= \\pi$)',
              x: LOG_PI,
              y: LOG_PI.map((lp) => 10 ** lp),
              dash: 'dashed',
              colour: tk.muted,
              width: 1,
              opacity: 0.7,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$\\log_{10}$ prevalence', limits: [-3, -0.3] },
          y: { label: 'metric', limits: [0, 1] },
        },
      )
    },
    [state.t, state.d, ap, tk],
  )

  const pi = 10 ** state.logPi
  const m = metricsAt(state.t, pi, state.d)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Which metrics move with prevalence"
      caption="One classifier, fixed: scores $\Gauss(0, 1)$ for negatives and $\Gauss(d, 1)$ for positives, positive when the score exceeds $t$. The horizontal axis is the prevalence on a log scale, from 1 in 1000 to 1 in 2. Balanced accuracy and AUROC are flat, because they use only rates within each true class. Accuracy rises as positives vanish, while $F_1$, MCC and average precision fall. Drag the vertical line to read the metrics at one prevalence."
      controls={
        <>
          <NumberField
            label="separation $d$"
            value={state.d}
            onChange={(v) => set({ d: v })}
            min={0.5}
            max={4}
            step={0.1}
          />
          <NumberField
            label="threshold $t$"
            value={state.t}
            onChange={(v) => set({ t: v })}
            min={-1}
            max={5}
            step={0.05}
          />
          <NumberField
            label="$\log_{10}$ prevalence"
            value={state.logPi}
            onChange={(v) => set({ logPi: v })}
            min={LOG_MIN}
            max={LOG_MAX}
            step={0.01}
          />
        </>
      }
      readouts={[
        { label: '$\\pi$', value: formatNumber(pi) },
        { label: 'TPR', value: formatNumber(m.tpr) },
        { label: 'FPR', value: formatNumber(m.fpr) },
        { label: 'precision', value: formatNumber(m.precision) },
        { label: 'accuracy', value: formatNumber(m.accuracy) },
        { label: 'balanced accuracy', value: formatNumber(m.balancedAccuracy) },
        { label: '$F_1$', value: formatNumber(m.f1) },
        { label: 'MCC', value: formatNumber(m.mcc) },
        { label: 'AP', value: formatNumber(averagePrecision(pi, state.d)) },
        { label: 'AUROC', value: formatNumber(auroc(state.d)) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 360}
        narrowAspect={1.1}
        build={build}
        overlay={
          <DraggableLine
            colour={tk.tab6}
            axis="x"
            value={state.logPi}
            min={LOG_MIN}
            max={LOG_MAX}
            step={0.01}
            label="prevalence"
            onChange={(v) => set({ logPi: snapLog(v) })}
          />
        }
      />
    </FigureFrame>
  )
}
