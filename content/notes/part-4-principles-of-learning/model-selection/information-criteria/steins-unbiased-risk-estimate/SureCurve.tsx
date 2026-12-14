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
  useSettled,
} from 'omai-render/react'
import { proxL1 } from 'omai-engine/optim'
import { Generator, keyFromPath, type Key } from 'omai-engine/random'
import { abs, add, cast, fromStorage, greater, mean, minimum, mul, square, sub, sum, toFlat } from 'omai-engine/tensor'

const T_MAX = 4
const STEP = 0.05
const THRESHOLDS = Array.from({ length: Math.round(T_MAX / STEP) + 1 }, (_, i) => i * STEP)
const THRESHOLD_COLUMN = fromStorage(Float64Array.from(THRESHOLDS), [THRESHOLDS.length, 1], 'float64')
const DRAWS = 50
const LOW = 0
const HIGH = 2

const clip = (v: number) => (Number.isFinite(v) ? Math.max(LOW, Math.min(HIGH, v)) : HIGH)
const fmt = (v: number) => (Number.isFinite(v) ? v.toFixed(3) : '—')
const argmin = (v: readonly number[]) => v.reduce((best, x, i) => (x < v[best] ? i : best), 0)

/** A sparse mean: the first k entries are ±signal, alternating in sign, and the rest are zero. */
const sparseMean = (n: number, k: number, signal: number) =>
  Float64Array.from({ length: n }, (_, i) => (i < k ? (i % 2 === 0 ? signal : -signal) : 0))

/**
 * One observation y = μ + ε with unit noise, and the loss per coordinate of soft thresholding at every threshold: one
 * proximal step of the ℓ1 norm per threshold, broadcast as a [thresholds, n] array.
 */
function draw(key: Key, mu: Float64Array) {
  const n = mu.length
  const eps = new Generator(key).normal([n]).data
  const y = Float64Array.from(mu, (m, i) => m + eps[i])
  const estimates = proxL1(fromStorage(y, [1, n], 'float64'), THRESHOLD_COLUMN)
  const loss = Array.from(toFlat(mean(square(sub(estimates, fromStorage(mu, [1, n], 'float64'))), 1)))
  return { y, loss }
}

/**
 * Stein's unbiased risk estimate of soft thresholding at every threshold, with unit noise variance:
 * SURE(t) = −n + Σᵢ min(yᵢ², t²) + 2 #{|yᵢ| > t}, as a [thresholds] array from one broadcast over [thresholds, n].
 * (The engine has SURE only inside `jamesStein`; this is the soft-thresholding form of Donoho and Johnstone.)
 */
function softThresholdSure(y: Float64Array) {
  const n = y.length
  const row = fromStorage(y, [1, n], 'float64')
  const kept = cast(greater(abs(row), THRESHOLD_COLUMN), 'float64')
  return Array.from(toFlat(add(sum(minimum(square(row), square(THRESHOLD_COLUMN)), 1), mul(sum(kept, 1), 2)))).map(
    (v) => v - n,
  )
}

/**
 * SURE for soft thresholding a sparse Gaussian mean, per coordinate, against the threshold t: SURE of one sample, the
 * loss of the thresholded estimate on that sample, and the risk, the average loss over 50 noise draws.
 */
export function SureCurve() {
  const { values: state, set } = useParams({ t: 1, n: 200, sparsity: 0.1, signal: 3, seed: 0 })
  const mu = useMemo(
    () => sparseMean(state.n, Math.round(state.sparsity * state.n), state.signal),
    [state.n, state.sparsity, state.signal],
  )
  const sample = useMemo(() => {
    const { y, loss } = draw(keyFromPath(0, 'sure-curve', state.seed), mu)
    const sure = softThresholdSure(y).map((v) => v / state.n)
    return { sure, loss }
  }, [mu, state.seed, state.n])
  // The risk over the noise draws reruns once the controls come to rest.
  const settled = useSettled(mu)
  const risk = useMemo(() => {
    const draws = Array.from({ length: DRAWS }, (_, r) => draw(keyFromPath(0, 'sure-curve/risk', r), settled))
    return THRESHOLDS.map((_, j) => draws.reduce((a, d) => a + d.loss[j], 0) / DRAWS)
  }, [settled])
  const stale = settled !== mu

  const at = Math.round(state.t / STEP)
  const sureBest = argmin(sample.sure)
  const riskBest = argmin(risk)
  const tk = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'SURE / $n$ (this sample)', x: THRESHOLDS, y: sample.sure.map(clip), colour: tk.tab0, width: 2 },
            {
              name: 'loss (this sample)',
              x: THRESHOLDS,
              y: sample.loss.map(clip),
              colour: tk.muted,
              width: 1,
              opacity: 0.7,
            },
            {
              name: 'risk',
              x: THRESHOLDS,
              y: risk.map(clip),
              colour: tk.fg,
              width: 2,
              dash: 'dashed',
              opacity: stale ? 0.4 : 1,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'threshold $t$', limits: [0, T_MAX] },
          y: { label: 'squared error per coordinate', limits: [LOW, HIGH] },
        },
      ),
    [sample, risk, stale, tk],
  )
  const snapT = (v: number) => Number(Math.max(0, Math.min(T_MAX, Math.round(v / STEP) * STEP)).toFixed(2))
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="SURE against the risk it estimates"
      caption={`A mean vector of length $n$ whose first entries are $\\pm$(size), alternating in sign, and the rest zero, observed with unit Gaussian noise and estimated by soft thresholding at $t$. Blue: SURE of one sample divided by $n$, computed from the observations alone. Thin grey: the loss of the thresholded estimate on that same sample, which needs the true mean. Ink, dashed: the risk, the average loss over ${DRAWS} noise draws. SURE follows the risk on average; on one sample it scatters about it by an amount that shrinks like $1/\\sqrt{n}$. Shorten the vector to $n = 10$ to see SURE's minimiser wander, and lengthen it to see SURE settle on the risk curve. Drag the handle to move $t$. Values are clipped to [${LOW}, ${HIGH}].`}
      controls={
        <>
          <NumberField
            label="threshold $t$"
            value={state.t}
            onChange={(v) => set({ t: v })}
            min={0}
            max={T_MAX}
            step={STEP}
            format={(v) => v.toFixed(2)}
          />
          <NumberField
            label="length $n$"
            value={state.n}
            onChange={(v) => set({ n: v })}
            min={10}
            max={5000}
            integer
            log
            ladder={[10, 50, 200, 1000, 5000]}
          />
          <NumberField
            label="fraction non-zero"
            value={state.sparsity}
            onChange={(v) => set({ sparsity: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField
            label="size of non-zero means"
            value={state.signal}
            onChange={(v) => set({ signal: v })}
            min={0.5}
            max={6}
            step={0.25}
          />
          <NumberField
            label="seed"
            value={state.seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'SURE / n at t', value: fmt(sample.sure[at]) },
        { label: 'loss at t', value: fmt(sample.loss[at]) },
        { label: 'risk at t', value: fmt(risk[at]) },
        { label: 't chosen by SURE', value: THRESHOLDS[sureBest].toFixed(2) },
        { label: 't best on risk', value: THRESHOLDS[riskBest].toFixed(2) },
        { label: "risk at SURE's t", value: fmt(risk[sureBest]) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={tk.tab1}
            axis="x"
            value={state.t}
            onChange={(v) => set({ t: snapT(v) })}
            min={0}
            max={T_MAX}
            step={STEP}
            label="t"
          />
        }
      />
    </FigureFrame>
  )
}
