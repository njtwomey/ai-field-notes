import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { FILTERS, wavedec, waverec, type Family } from '../_shared/wavelets'
import { Generator } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

type Rule = 'soft' | 'hard'

const RULES: { value: Rule; label: string }[] = [
  { value: 'soft', label: 'soft' },
  { value: 'hard', label: 'hard' },
]
const FAMILIES: { value: Family; label: string }[] = [
  { value: 'haar', label: 'Haar' },
  { value: 'db4', label: 'db4' },
]

const N = 1024
const LEVELS = 6
const T = Array.from({ length: N }, (_, n) => n / N)
// Donoho and Johnstone's HeaviSine: a sinusoid with two jumps.
const TRUTH = T.map((t) => 4 * Math.sin(4 * Math.PI * t) - Math.sign(t - 0.3) - Math.sign(0.72 - t))
const NOISE = (() => {
  const g = new Generator(11)
  return Array.from({ length: N }, () => item(g.normal([])))
})()

const median = (v: number[]) => {
  const s = [...v].sort((a, b) => a - b)
  return s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2
}

/**
 * Wavelet shrinkage: transform, threshold the detail coefficients, invert. Noise spreads evenly over all coefficients,
 * while a piecewise-smooth signal concentrates in a few large ones, so a threshold removes mostly noise.
 */
export function DenoiseExplorer() {
  const tokens = useTokens()
  const { values, set } = useParams({ sigma: 0.5, multiplier: 1, rule: 'soft' as Rule, family: 'db4' as Family })

  const r = useMemo(() => {
    const y = TRUTH.map((v, n) => v + values.sigma * NOISE[n])
    const h = FILTERS[values.family]
    const { approx, details } = wavedec(y, h, LEVELS)
    // Noise level from the finest details: median absolute deviation / 0.6745.
    const sigmaHat = median(Array.from(details[0], Math.abs)) / 0.6745
    const lambda = values.multiplier * sigmaHat * Math.sqrt(2 * Math.log(N))
    let kept = 0
    const shrink = (d: Float64Array) =>
      d.map((v) => {
        const a = Math.abs(v)
        if (a <= lambda) return 0
        kept++
        return values.rule === 'hard' ? v : Math.sign(v) * (a - lambda)
      })
    const cleaned = waverec(approx, details.map(shrink), h)
    const mse = (v: ArrayLike<number>) => TRUTH.reduce((s, t, n) => s + (v[n] - t) ** 2, 0) / N
    const total = details.reduce((s, d) => s + d.length, 0)
    return { y, cleaned: Array.from(cleaned), sigmaHat, lambda, mseNoisy: mse(y), mseClean: mse(cleaned), kept, total }
  }, [values.sigma, values.multiplier, values.rule, values.family])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'noisy', x: T, y: r.y, colour: tokens.muted, width: 1, opacity: 0.7 },
            { name: 'denoised', x: T, y: r.cleaned, colour: tokens.tab0 },
            { name: 'true signal', x: T, y: TRUTH, colour: tokens.tab1, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: '$t$', limits: [0, 1] }, y: { label: 'value', limits: [-8, 6] } },
      ),
    [r, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Thresholding wavelet coefficients"
      caption="HeaviSine, a sinusoid with two jumps, plus white Gaussian noise; 1,024 samples and a 6-level orthogonal DWT. Detail coefficients smaller than the threshold $\lambda$ are set to zero (hard) or shrunk toward zero by $\lambda$ (soft); the approximation is kept. $\lambda$ is a multiple of the universal threshold $\hat{\sigma}\sqrt{2 \ln N}$, with $\hat{\sigma}$ estimated from the finest details by the median absolute deviation. At multiplier 0 nothing is removed; at 1, soft thresholding gives a visibly smooth estimate that keeps the jumps sharp."
      controls={
        <>
          <NumberField
            label="noise $\sigma$"
            value={values.sigma}
            onChange={(v) => set({ sigma: v })}
            min={0.1}
            max={1.5}
            step={0.05}
          />
          <NumberField
            label="threshold (× universal)"
            value={values.multiplier}
            onChange={(v) => set({ multiplier: v })}
            min={0}
            max={2}
            step={0.05}
          />
          <Choice label="rule" value={values.rule} onChange={(v) => set({ rule: v })} options={RULES} />
          <Choice label="wavelet" value={values.family} onChange={(v) => set({ family: v })} options={FAMILIES} />
        </>
      }
      readouts={[
        { label: '$\\hat{\\sigma}$ (MAD)', value: formatNumber(r.sigmaHat) },
        { label: '$\\lambda$', value: formatNumber(r.lambda) },
        { label: 'details kept', value: `${r.kept} of ${r.total}` },
        { label: 'MSE noisy', value: formatNumber(r.mseNoisy) },
        { label: 'MSE denoised', value: formatNumber(r.mseClean) },
      ]}
    >
      <ResponsiveChart aspect={720 / 340} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
