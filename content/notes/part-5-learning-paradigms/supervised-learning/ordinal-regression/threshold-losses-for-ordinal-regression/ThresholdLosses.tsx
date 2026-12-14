import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { MathText } from '@/components/content/MathText'
import { intervalOf, softplus } from '../_shared/ordinal'
import { linspace, toFlat } from 'omai-engine/tensor'

type Surrogate = 'hinge' | 'logistic'
const SURROGATES: { value: Surrogate; label: string }[] = [
  { value: 'hinge', label: 'hinge' },
  { value: 'logistic', label: 'logistic' },
]
const S = toFlat(linspace(-6, 6, 481))
const GAP = 0.2

/** The surrogate penalty for a margin z: the score should sit on the correct side of a threshold by z. */
const penalty = (kind: Surrogate, z: number) => (kind === 'hinge' ? Math.max(0, 1 - z) : softplus(-z))

/** Immediate-threshold and all-threshold losses (Rennie & Srebro) for true class y (0-based), as functions of s. */
function losses(kind: Surrogate, th: number[], y: number, s: number) {
  let immediate = 0
  let all = 0
  th.forEach((t, j) => {
    // Thresholds below the true class should lie below s; the rest above it.
    const z = j < y ? s - t : t - s
    const l = penalty(kind, z)
    all += l
    if (j === y - 1 || j === y) immediate += l
  })
  return { immediate, all, error: Math.abs(intervalOf(s, th) - y) }
}

/** The top of a y range that starts at 0 and only grows, so the axis holds still as the controls move. */
function useHeldTop(peak: number): number {
  const [held, setHeld] = useState(peak)
  if (peak > held) setHeld(peak)
  return Math.max(held, peak)
}

/**
 * The two threshold losses for a five-class problem as a function of the score, against the absolute error of the
 * class the score falls in. All-threshold steepens at every threshold crossed; immediate-threshold keeps one slope
 * past the neighbouring thresholds.
 */
export function ThresholdLosses() {
  const t = useTokens()
  const { values: state, set } = useParams({ y: 2, kind: 'hinge' as Surrogate })
  const [theta, setTheta] = useState([-3, -1, 1, 3])

  const setThreshold = (j: number) => (v: number) =>
    setTheta((th) => {
      const lo = j > 0 ? th[j - 1] + GAP : -5.5
      const hi = j < th.length - 1 ? th[j + 1] - GAP : 5.5
      const next = th.slice()
      next[j] = Math.round(Math.min(hi, Math.max(lo, v)) * 100) / 100
      return next
    })

  const [t0, t1, t2, t3] = theta
  const rows = useMemo(() => {
    const th = [t0, t1, t2, t3]
    return S.map((s) => losses(state.kind, th, state.y - 1, s))
  }, [state.kind, state.y, t0, t1, t2, t3])

  // A score far into the worst class, to compare how the two losses grow with distance.
  const far = losses(state.kind, theta, state.y - 1, state.y <= 3 ? 5.5 : -5.5)
  const top = useHeldTop(Math.max(...rows.map((r) => Math.max(r.all, r.immediate, r.error))))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'all threshold', x: S, y: rows.map((r) => r.all), colour: t.tab0 },
            { name: 'immediate threshold', x: S, y: rows.map((r) => r.immediate), colour: t.tab1 },
            { name: 'absolute error', x: S, y: rows.map((r) => r.error), colour: t.tab2, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: 'score $s$', limits: [-6, 6] }, y: { label: 'loss', limits: [0, top * 1.05] } },
      ),
    [rows, top, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Immediate-threshold and all-threshold losses"
      caption={
        <MathText text="Five classes and thresholds $\theta_1 < \dots < \theta_4$. For the chosen true class, the chart plots each loss against the score $s$; the dashed green step is the absolute error of the class $s$ falls in. Immediate-threshold (orange) only penalises the two thresholds that bound the true class, so its slope stays the same however many thresholds $s$ crosses. All-threshold (blue) adds a penalty for every threshold on the wrong side, so its slope rises by one at each threshold crossed. With the hinge it never falls below the absolute error; with the logistic surrogate it never falls below $\log 2$ times the absolute error. Drag the thresholds." />
      }
      controls={
        <>
          <NumberField
            label="true class $y$"
            integer
            value={state.y}
            onChange={(v) => set({ y: v })}
            min={1}
            max={5}
            step={1}
          />
          <Choice label="surrogate" value={state.kind} options={SURROGATES} onChange={(v) => set({ kind: v })} />
        </>
      }
      readouts={[
        { label: 'at the far end: absolute error', value: far.error },
        { label: 'all threshold', value: formatNumber(far.all) },
        { label: 'immediate threshold', value: formatNumber(far.immediate) },
      ]}
    >
      <div role="img" aria-label="Threshold losses against the score">
        <ResponsiveChart
          aspect={720 / 320}
          narrowAspect={1.3}
          build={build}
          overlay={
            <>
              {theta.map((v, j) => (
                <DraggableLine
                  colour={t.tab3}
                  key={j}
                  axis="x"
                  value={v}
                  onChange={setThreshold(j)}
                  min={-5.5}
                  max={5.5}
                  label={`θ${j + 1}`}
                />
              ))}
            </>
          }
        />
      </div>
    </FigureFrame>
  )
}
