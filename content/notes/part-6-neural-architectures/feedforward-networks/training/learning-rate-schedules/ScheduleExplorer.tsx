import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  cosineDecay,
  inverseSqrtDecay,
  joinSchedules,
  type LearningRateSchedule,
  linearSchedule,
  multiStepDecay,
  warmupCosineDecay,
} from 'omai-engine/optim'

const TOTAL = 10_000
const PEAK = 1
const POINTS = 501
const Y_RANGE: [number, number] = [0, 1.05]
const X_RANGE: [number, number] = [0, TOTAL]
const TS = Array.from({ length: POINTS }, (_, i) => (i * TOTAL) / (POINTS - 1))

/** Multiply by 0.1 at 50% and at 75% of training. */
const stepDecay = multiStepDecay(PEAK, [0.5 * TOTAL, 0.75 * TOTAL], 0.1)

/** Half a cosine period from the peak to zero over the whole run. */
const cosine = cosineDecay(PEAK, TOTAL)

/** Linear warmup over `w` steps, then cosine decay to zero at the end of training. */
const warmupCosine = (w: number): LearningRateSchedule =>
  warmupCosineDecay({ start: 0, peak: PEAK, end: 0, warmupSteps: w, totalSteps: TOTAL })

/** The transformer schedule: linear warmup, then decay as 1/√t, scaled to reach the peak at t = w. */
const inverseSqrt = (w: number): LearningRateSchedule => {
  const w1 = Math.max(w, 1)
  // After the warmup, 1/√(1 + (t − w)/w) = √(w / t).
  return joinSchedules([linearSchedule(0, PEAK, w1), inverseSqrtDecay(PEAK, 1, w1)], [w1])
}

const mean = (f: LearningRateSchedule) => {
  let s = 0
  for (let t = 0; t < TOTAL; t++) s += f(t)
  return s / TOTAL
}

export function ScheduleExplorer() {
  const tokens = useTokens()
  const { values, set } = useParams({ warmup: 1000 })
  const w = values.warmup

  const view = useMemo(() => {
    const wc = warmupCosine(w)
    const is = inverseSqrt(w)
    return {
      curves: [
        { name: 'step decay', y: TS.map(stepDecay) },
        { name: 'cosine', y: TS.map(cosine) },
        { name: 'warmup + cosine', y: TS.map(wc) },
        { name: 'warmup + $1/\\sqrt{t}$', y: TS.map(is) },
      ],
      means: [mean(stepDecay), mean(cosine), mean(wc), mean(is)],
    }
  }, [w])

  const build = useCallback(
    (fig: Figure) => {
      const colours = [tokens.tab0, tokens.tab1, tokens.tab2, tokens.tab3]
      return cartesian([lines(view.curves.map((c, i) => ({ name: c.name, x: TS, y: c.y, colour: colours[i] })))], {
        figure: fig,
        x: { label: 'step $t$', limits: X_RANGE },
        y: { label: '$\\eta_t / \\eta_{\\max}$', limits: Y_RANGE },
      })
    },
    [view, tokens],
  )

  const setWarmup = (v: number) => set({ warmup: Math.min(3000, Math.max(0, Math.round(v / 50) * 50)) })

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Learning-rate schedules"
      caption={`Step size as a fraction of its peak over ${TOTAL.toLocaleString('en')} steps. Step decay divides by 10 at 50% and 75% of training. Cosine decays from the peak to zero along half a cosine period. The warmup schedules rise linearly from zero to the peak; drag the vertical line or use the slider to set the warmup length. After warmup, one follows a cosine to zero and the other decays as $1/\\sqrt{t}$, as in the original transformer.`}
      controls={
        <NumberField label="warmup steps" value={w} onChange={setWarmup} min={0} max={3000} step={50} integer />
      }
      readouts={[
        { label: 'mean step, step decay', value: formatNumber(view.means[0]) },
        { label: 'mean step, cosine', value: formatNumber(view.means[1]) },
        { label: 'mean step, warmup + cosine', value: formatNumber(view.means[2]) },
        { label: 'mean step, warmup + $1/\\sqrt{t}$', value: formatNumber(view.means[3]) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 320}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={tokens.tab4}
            axis="x"
            value={w}
            onChange={setWarmup}
            min={0}
            max={3000}
            step={50}
            label="end of warmup"
          />
        }
      />
    </FigureFrame>
  )
}
