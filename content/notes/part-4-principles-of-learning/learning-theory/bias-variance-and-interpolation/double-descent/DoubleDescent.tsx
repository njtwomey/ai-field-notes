import { useCallback, useMemo } from 'react'
import { cartesian, type Curve, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const D = 200
type Signal = 'spread' | 'decaying'

/** Coefficients of the true linear model over all D features, normalised to ‖β‖ = 1. */
function coefficients(signal: Signal): number[] {
  const raw = Array.from({ length: D }, (_, j) => (signal === 'spread' ? 1 : 1 / (j + 1)))
  const norm = Math.hypot(...raw)
  return raw.map((b) => b / norm)
}

/**
 * Expected test and training error of minimum-norm least squares on the first p of D independent standard Gaussian
 * features (Belkin, Hsu & Xu 2020). The unused features act as extra noise of variance ‖β_rest‖². Undefined within one
 * of the interpolation threshold p = n, where the expectation is infinite.
 */
function risk(p: number, n: number, sigma2: number, cum: number[]) {
  const used = cum[p]
  const noise = cum[D] - used + sigma2
  const train = p < n ? (noise * (n - p)) / n : 0
  if (p <= n - 2) return { test: noise * (1 + p / (n - p - 1)), train }
  if (p >= n + 2) return { test: used * (1 - n / p) + noise * (1 + n / (p - n - 1)), train }
  return { test: NaN, train }
}

const SIGNALS: { value: Signal; label: string }[] = [
  { value: 'spread', label: 'spread evenly' },
  { value: 'decaying', label: 'decaying, $\\beta_j \\propto 1/j$' },
]

/** Test error of least squares against the number of features used, across the interpolation threshold p = n. */
export function DoubleDescent() {
  const t = useTokens()
  const { values, set } = useParams({ p: 120, n: 40, sigma: 0.3, signal: 'spread' as Signal })

  const cum = useMemo(() => {
    const beta = coefficients(values.signal)
    const out = [0]
    beta.forEach((b, j) => out.push(out[j] + b * b))
    return out
  }, [values.signal])
  const s2 = values.sigma ** 2

  const series = useMemo((): Curve[] => {
    const ps = Array.from({ length: D }, (_, i) => i + 1)
    const tests = ps.map((q) => risk(q, values.n, s2, cum).test)
    const trains = ps.map((q) => risk(q, values.n, s2, cum).train)
    const null0 = cum[D] + s2
    return [
      {
        name: 'test error',
        x: ps,
        y: tests.map((v) => (Number.isFinite(v) ? Math.min(v, 1e3) : NaN)),
        colour: t.tab0,
        width: 2,
      },
      { name: 'training error', x: ps, y: trains.map((v) => Math.max(v, 0.01)), colour: t.tab1, width: 2 },
      { name: 'predict zero', x: [1, D], y: [null0, null0], colour: t.muted, width: 1, opacity: 0.7, dash: 'dashed' },
      { name: '$p = n$', x: [values.n, values.n], y: [0.01, 100], colour: t.fg, width: 2, dash: 'dashed' },
    ]
  }, [values.n, s2, cum, t])

  const at = risk(values.p, values.n, s2, cum)

  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(series)], {
        figure: fig,
        x: { label: 'number of features $p$', limits: [1, D] },
        y: { label: 'mean squared error', limits: [0.01, 100], scale: 'log' },
      }),
    [series],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Test error across the interpolation threshold"
      caption="Least squares on the first $p$ of 200 independent Gaussian features, from $n$ training points; the true model uses all 200 features. Below $p = n$ the fit is ordinary least squares; above it, the fit is the minimum-norm interpolant and the training error is zero. The curves are exact expectations: test error in blue, training error in orange, and the error of predicting zero as the grey dashed line. The test error peaks where the model first interpolates, then falls again. With the signal spread over all features, the largest model beats every small one; with a decaying signal it does not. Drag the $p$ line or use the fields."
      controls={
        <>
          <NumberField
            label="features used $p$"
            value={values.p}
            onChange={(v) => set({ p: v })}
            min={1}
            max={D}
            step={1}
            integer
          />
          <NumberField
            label="training points $n$"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={10}
            max={100}
            step={5}
            integer
          />
          <NumberField
            label="noise $\sigma$"
            value={values.sigma}
            onChange={(v) => set({ sigma: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <Select
            label="true coefficients"
            value={values.signal}
            options={SIGNALS}
            onChange={(v) => set({ signal: v })}
          />
        </>
      }
      readouts={[
        { label: 'p / n', value: formatNumber(values.p / values.n) },
        { label: 'expected test error', value: Number.isFinite(at.test) ? formatNumber(at.test) : '∞' },
        { label: 'expected training error', value: formatNumber(at.train) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 340}
        narrowAspect={1.2}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab2}
            axis="x"
            value={values.p}
            onChange={(v) => set({ p: v })}
            min={1}
            max={D}
            step={1}
            label="$p$"
          />
        }
      />
    </FigureFrame>
  )
}
