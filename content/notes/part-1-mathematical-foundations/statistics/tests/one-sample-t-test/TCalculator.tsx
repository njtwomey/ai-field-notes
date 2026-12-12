import { useCallback, useMemo, useState } from 'react'
import { band, cartesian, lines } from 'omai-render/charts'
import { type Figure, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { studentT } from 'omai-engine/dists'
import { normalPdf, stdtr, stdtrit } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** An upper axis limit that grows with the data and never shrinks. */
function useHeldTop(peak: number): number {
  const [held, setHeld] = useState(peak)
  if (peak > held) setHeld(peak)
  return Math.max(held, peak)
}

/** One-sample t-test from summary statistics, with the observed t against its null distribution. */
export function TCalculator() {
  const tokens = useTokens()
  const { values, set } = useParams({ mean: 5.2, mu0: 4.5, sd: 1.2, n: 16 })

  const result = useMemo(() => {
    const df = values.n - 1
    const se = values.sd / Math.sqrt(values.n)
    const t = (values.mean - values.mu0) / se
    const p = 2 * (1 - item(stdtr(df, Math.abs(t))))
    const q = item(stdtrit(df, 0.975))
    const lim = Math.max(5, Math.abs(t) + 1)
    const grid = linspace(-lim, lim, 400)
    const xs = toFlat(grid)
    const density = toFlat(studentT(df).prob(grid))
    const normal = toFlat(normalPdf(grid))
    const tail = (keep: (x: number) => boolean) => {
      const inside = xs.map((_, i) => i).filter((i) => keep(xs[i]))
      return { x: inside.map((i) => xs[i]), lower: inside.map(() => 0), upper: inside.map((i) => density[i]) }
    }
    const tails = [tail((x) => x <= -Math.abs(t)), tail((x) => x >= Math.abs(t))].filter((r) => r.x.length > 1)
    return {
      xs,
      density,
      normal,
      tails,
      lim,
      peak: Math.max(...density, ...normal),
      t,
      df,
      p,
      se,
      lower: values.mean - q * se,
      upper: values.mean + q * se,
    }
  }, [values.mean, values.mu0, values.sd, values.n])

  const xRange = useHeldRange([-result.lim, result.lim])
  const top = useHeldTop(result.peak * 1.04)
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band(result.tails.map((r) => ({ name: 'p-value', ...r, colour: tokens.tab0 }))),
          lines([
            { name: `t, ${result.df} df`, x: result.xs, y: result.density, colour: tokens.tab0 },
            { name: 'standard normal', x: result.xs, y: result.normal, colour: tokens.tab2, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: 't', limits: xRange }, y: { label: 'density', limits: [0, top] } },
      ),
    [result, xRange, top, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One-sample t-test from summary statistics"
      caption="The curve is the t distribution with n − 1 degrees of freedom, the distribution of the statistic when H₀ is true. The shaded tails beyond ±t are the two-sided p-value. The dashed normal curve has thinner tails; the difference matters for small n."
      controls={
        <>
          <NumberField
            label="sample mean x̄"
            value={values.mean}
            onChange={(v) => set({ mean: v })}
            min={3}
            max={7}
            step={0.05}
          />
          <NumberField
            label="null value μ₀"
            value={values.mu0}
            onChange={(v) => set({ mu0: v })}
            min={3}
            max={7}
            step={0.05}
          />
          <NumberField
            label="sample standard deviation s"
            value={values.sd}
            onChange={(v) => set({ sd: v })}
            min={0.2}
            max={3}
            step={0.05}
          />
          <NumberField
            label="sample size n"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={2}
            max={100}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 't', value: formatNumber(result.t) },
        { label: 'df', value: result.df },
        { label: 'p (two-sided)', value: formatNumber(result.p) },
        { label: '95% interval', value: `[${formatNumber(result.lower)}, ${formatNumber(result.upper)}]` },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
