import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator } from 'omai-engine/random'
import { histogram as binCounts } from 'omai-engine/stats'
import { item, toFlat } from 'omai-engine/tensor'

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z))
const DATASETS = 200
const HIST_BINS = 30

type Estimator = 'l1' | 'l2' | 'l2debiased'
const ESTIMATORS: { value: Estimator; label: string }[] = [
  { value: 'l1', label: 'ECE (L1)' },
  { value: 'l2', label: 'squared (L2)' },
  { value: 'l2debiased', label: 'squared, debiased' },
]

/**
 * Sampling distribution of binned calibration-error estimators. Each simulated test set has n cases with true
 * probability σ(z), z ~ N(0, 1.5²), a label drawn from it, and a model prediction σ(k z). The estimators are computed
 * on 200 such test sets; the dashed line is the population value, from one very large sample.
 */
export function EceBias() {
  const { values: state, set } = useParams({ est: 'l1' as Estimator, k: 1, n: 500, bins: 15 })

  // Population calibration error of the model σ(kz) against the truth σ(z), from a large fixed sample.
  const truth = useMemo(() => {
    const g = new Generator(123)
    let l1 = 0
    let l2 = 0
    const N = 40000
    for (let i = 0; i < N; i++) {
      const z = 1.5 * item(g.normal([]))
      const gap = sigmoid(z) - sigmoid(state.k * z)
      l1 += Math.abs(gap)
      l2 += gap * gap
    }
    return { l1: l1 / N, l2: l2 / N }
  }, [state.k])

  const estimates = useMemo(() => {
    const g = new Generator(5)
    const m = state.bins
    const out: number[] = []
    for (let d = 0; d < DATASETS; d++) {
      const sumP = new Float64Array(m)
      const sumY = new Float64Array(m)
      const cnt = new Float64Array(m)
      for (let i = 0; i < state.n; i++) {
        const z = 1.5 * item(g.normal([]))
        const y = item(g.uniform([])) < sigmoid(z) ? 1 : 0
        const p = sigmoid(state.k * z)
        const b = Math.min(m - 1, Math.floor(p * m))
        sumP[b] += p
        sumY[b] += y
        cnt[b]++
      }
      let e = 0
      for (let b = 0; b < m; b++) {
        if (!cnt[b]) continue
        const w = cnt[b] / state.n
        const gap = sumY[b] / cnt[b] - sumP[b] / cnt[b]
        if (state.est === 'l1') e += w * Math.abs(gap)
        else {
          e += w * gap * gap
          if (state.est === 'l2debiased' && cnt[b] > 1) {
            const f = sumY[b] / cnt[b]
            e -= (w * f * (1 - f)) / (cnt[b] - 1)
          }
        }
      }
      out.push(e)
    }
    return out
  }, [state.k, state.n, state.bins, state.est])

  const target = state.est === 'l1' ? truth.l1 : truth.l2
  const lo = Math.min(0, ...estimates)
  const hi = Math.max(...estimates, target) * 1.05 || 1e-3
  const counts = toFlat(binCounts(estimates, { bins: HIST_BINS, range: [lo, hi] }).counts)
  const mean = estimates.reduce((a, b) => a + b, 0) / estimates.length
  const top = Math.max(...counts) * 1.1

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(estimates, {
            bins: HIST_BINS,
            range: [lo, hi],
            name: 'estimates',
            colour: t.tab0,
            opacity: 0.85,
          }),
          lines([
            { name: 'population value', x: [target, target], y: [0, top], colour: t.fg, width: 2, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'estimated calibration error', limits: [lo, hi] },
          y: { label: 'test sets', limits: [0, top] },
        },
      ),
    [estimates, lo, hi, target, top, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Binned calibration error is biased upwards"
      caption="Histogram of the binned estimate over 200 simulated test sets of n cases each. The dashed line is the population calibration error of the model. At sharpness k = 1 the model is perfectly calibrated, so the true value is 0, yet every L1 estimate is positive; more bins and fewer cases make it worse. The debiased squared estimator subtracts each bin's estimated sampling variance and is centred near the truth."
      controls={
        <>
          <Select label="estimator" value={state.est} options={ESTIMATORS} onChange={(v) => set({ est: v })} />
          <NumberField
            label="model sharpness k"
            value={state.k}
            onChange={(v) => set({ k: v })}
            min={0.5}
            max={2}
            step={0.05}
            slider={false}
          />
          <NumberField
            label="cases n"
            value={state.n}
            onChange={(v) => set({ n: v })}
            min={100}
            max={3000}
            step={100}
            integer
            slider={false}
          />
          <NumberField
            label="bins"
            value={state.bins}
            onChange={(v) => set({ bins: v })}
            min={2}
            max={30}
            step={1}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'population value', value: formatNumber(target) },
        { label: 'mean estimate', value: formatNumber(mean) },
        { label: 'bias', value: formatNumber(mean - target) },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
