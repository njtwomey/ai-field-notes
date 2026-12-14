import { useCallback, useMemo } from 'react'
import { Generator } from 'omai-engine/random'
import { ndtr, normalPdf } from 'omai-engine/numerics/special'
import { histogram } from 'omai-engine/stats'
import { item, mean, std, toFlat } from 'omai-engine/tensor'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, Toggle, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

type FId = 'quadratic' | 'cosine' | 'step'

type Objective = {
  label: string
  f: (z: number) => number
  /** f′(z); zero almost everywhere for the step. */
  df: (z: number) => number
  /** E f(z) for z ~ N(μ, σ²), used as the baseline. */
  mean: (mu: number, sigma: number) => number
  /** The exact gradient d/dμ E f(z). */
  grad: (mu: number, sigma: number) => number
}

const OBJECTIVES: Record<FId, Objective> = {
  quadratic: {
    label: 'f(z) = z²',
    f: (z) => z * z,
    df: (z) => 2 * z,
    mean: (mu, s) => mu * mu + s * s,
    grad: (mu) => 2 * mu,
  },
  cosine: {
    label: 'f(z) = cos z',
    f: Math.cos,
    df: (z) => -Math.sin(z),
    mean: (mu, s) => Math.cos(mu) * Math.exp((-s * s) / 2),
    grad: (mu, s) => -Math.sin(mu) * Math.exp((-s * s) / 2),
  },
  step: {
    label: 'f(z) = 1[z > 0]',
    f: (z) => (z > 0 ? 1 : 0),
    df: () => 0,
    mean: (mu, s) => item(ndtr(mu / s)),
    grad: (mu, s) => item(normalPdf(mu / s)) / s,
  },
}
const IDS = Object.keys(OBJECTIVES) as FId[]

const REPEATS = 2000
const BINS = 45

const quantile = (sorted: number[], q: number) => sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))]
const meanSd = (xs: number[]) => ({ mean: item(mean(xs)), sd: item(std(xs, undefined, { ddof: 1 })) })

/**
 * A histogram as a line through bin centres, so two estimators can share one chart without hiding each other. Heights
 * are densities over all the estimates, including those outside [lo, hi].
 */
function histogramLine(values: number[], lo: number, hi: number) {
  const width = (hi - lo) / BINS
  const counts = toFlat(histogram(values, { bins: BINS, range: [lo, hi] }).counts)
  return { x: counts.map((_, i) => lo + (i + 0.5) * width), y: counts.map((c) => c / (values.length * width)) }
}

/**
 * The spread of two unbiased estimators of d/dμ E_{z ~ N(μ, σ²)} f(z): the reparameterisation (pathwise) estimator
 * f′(μ + σε) and the score-function estimator (f(z) − b)(z − μ)/σ². Each estimate averages K samples; the histogram is
 * over 2,000 independent estimates.
 */
export function GradientEstimators() {
  const { values, set } = useParams({
    objective: 'quadratic' as FId,
    mu: 1,
    sigma: 1,
    k: 1,
    baseline: false as boolean,
  })
  const { mu, sigma, k, baseline } = values
  const obj = OBJECTIVES[values.objective]
  const tokens = useTokens()
  const truth = obj.grad(mu, sigma)

  const result = useMemo(() => {
    const eps = toFlat(new Generator(12).normal([REPEATS * k], 0, 1))
    const b = baseline ? obj.mean(mu, sigma) : 0
    const pathwise: number[] = []
    const score: number[] = []
    for (let i = 0; i < REPEATS; i++) {
      let p = 0
      let s = 0
      for (let j = 0; j < k; j++) {
        const e = eps[i * k + j]
        const z = mu + sigma * e
        p += obj.df(z)
        s += ((obj.f(z) - b) * e) / sigma
      }
      pathwise.push(p / k)
      score.push(s / k)
    }
    const all = [...pathwise, ...score].sort((a, c) => a - c)
    let lo = Math.min(quantile(all, 0.01), truth)
    let hi = Math.max(quantile(all, 0.99), truth)
    if (hi - lo < 1e-6) {
      lo -= 0.5
      hi += 0.5
    }
    const pad = (hi - lo) * 0.05
    lo -= pad
    hi += pad
    return {
      lo,
      hi,
      pathLine: histogramLine(pathwise, lo, hi),
      scoreLine: histogramLine(score, lo, hi),
      pathwise: meanSd(pathwise),
      score: meanSd(score),
    }
  }, [obj, mu, sigma, k, baseline, truth])

  // A zero-variance estimator is a single spike; scale the axis to the other curve so both stay readable.
  const { pathLine, scoreLine } = result
  const top = 1.15 * Math.max(...scoreLine.y, ...(result.pathwise.sd > 1e-9 ? pathLine.y : []))
  const summary = (m: { mean: number; sd: number }) => `${formatNumber(m.mean)} ± ${formatNumber(m.sd)}`

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'reparameterisation', x: pathLine.x, y: pathLine.y, colour: tokens.tab0 },
            { name: 'score function', x: scoreLine.x, y: scoreLine.y, colour: tokens.tab1 },
            { name: 'true gradient', x: [truth, truth], y: [0, top], dash: 'dashed', colour: tokens.fg },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'gradient estimate', limits: [result.lo, result.hi] },
          y: { label: 'density', limits: [0, top] },
        },
      ),
    [pathLine, scoreLine, truth, top, result.lo, result.hi, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Two unbiased gradients, very different noise"
      caption="Both estimators target the same number, the derivative of E f(z) with respect to μ for z ~ N(μ, σ²). Each curve is a histogram of 2,000 independent estimates, each averaging K samples. The reparameterisation estimator uses f′ and is usually far less noisy. The score-function estimator uses only values of f; a baseline b = E f(z) subtracted from f removes much of its noise without adding bias. For the step function f′ is zero almost everywhere, so the reparameterisation estimator returns 0 every time and is wrong, while the score function stays correct."
      controls={
        <>
          <Select
            label="objective"
            value={values.objective}
            onChange={(v) => set({ objective: v })}
            options={IDS.map((v) => ({ value: v, label: OBJECTIVES[v].label }))}
          />
          <NumberField label="mean μ" value={mu} onChange={(v) => set({ mu: v })} min={-2} max={2} step={0.1} />
          <NumberField
            label="standard deviation σ"
            value={sigma}
            onChange={(v) => set({ sigma: v })}
            min={0.2}
            max={2}
            step={0.1}
          />
          <NumberField
            label="samples per estimate K"
            value={k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={50}
            integer
            ladder={[1, 5, 10, 50]}
          />
          <Toggle label="score-function baseline" value={baseline} onChange={(v) => set({ baseline: v })} />
        </>
      }
      readouts={[
        { label: 'true gradient', value: formatNumber(truth) },
        { label: 'reparameterisation, mean ± sd', value: summary(result.pathwise) },
        { label: 'score function, mean ± sd', value: summary(result.score) },
      ]}
    >
      <ResponsiveChart aspect={720 / 320} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
