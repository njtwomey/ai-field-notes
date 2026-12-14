import { useCallback, useMemo } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, useHeldRange } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { zeroRange } from '../../_shared/figure-helpers'
import { Generator, keyFromPath } from 'omai-engine/random'
import { ndtri, normalPdf } from 'omai-engine/numerics/special'
import { item } from 'omai-engine/tensor'
import { requiredN, sampleBinomial, twoProportionZ, zTestPower } from '../../_shared/ab'

const SIMULATIONS = 400
const pct = (v: number) => `${(100 * v).toFixed(2)}%`
const pp = (v: number) => `${(100 * v).toFixed(2)} pp`

/**
 * An A/B test on conversion: the sampling distribution of the observed difference under H₀ and under the true lift,
 * the rejection region, and one simulated experiment with its confidence interval. Power is computed by the normal
 * formula and checked by simulating many experiments.
 */
export function AbSimulator() {
  const t = useTokens()
  const { values, set } = useParams({ baseline: 0.1, lift: 1, n: 14751, alpha: 0.05, seed: 1 })
  const { baseline, lift, n, alpha, seed } = values
  const p0 = baseline
  const p1 = Math.min(Math.max(baseline + lift / 100, 0.001), 0.999)

  const r = useMemo(() => {
    const draws = new Generator(keyFromPath(0, seed))
    const uniform = () => item(draws.uniform([]))
    const one = twoProportionZ(sampleBinomial(n, p0, uniform), n, sampleBinomial(n, p1, uniform), n, alpha)
    let rejections = 0
    for (let i = 0; i < SIMULATIONS; i++) {
      const test = twoProportionZ(sampleBinomial(n, p0, uniform), n, sampleBinomial(n, p1, uniform), n, alpha)
      if (test.p < alpha) rejections++
    }
    return { one, simulatedPower: rejections / SIMULATIONS }
  }, [n, p0, p1, alpha, seed])

  const chart = useMemo(() => {
    const bar = (p0 + p1) / 2
    const s0 = Math.sqrt((2 * bar * (1 - bar)) / n)
    const s1 = Math.sqrt((p0 * (1 - p0) + p1 * (1 - p1)) / n)
    const delta = p1 - p0
    const crit = item(ndtri(1 - alpha / 2)) * s0
    const lo = Math.min(-4 * s0, delta - 4 * s1)
    const hi = Math.max(4 * s0, delta + 4 * s1)
    const grid = Array.from({ length: 241 }, (_, i) => lo + ((hi - lo) * i) / 240)
    const density = (d: number, mu: number, s: number) => item(normalPdf((d - mu) / s)) / (s * 100)
    const x = grid.map((d) => 100 * d)
    const h0 = grid.map((d) => density(d, 0, s0))
    const h1 = grid.map((d) => density(d, delta, s1))
    // The power: the true-lift density over the rejection region, NaN elsewhere so the band fills only the tails.
    const tails = grid.map((d, i) => (d >= crit || d <= -crit ? h1[i] : NaN))
    const tick = density(crit, 0, s0) * 6
    // The experiment and its interval sit a tenth of the way up, clear of the axis and the curves' tails.
    const lift = 0.1 * Math.max(...h0, ...h1)
    return { x, h0, h1, tails, crit, tick, lift }
  }, [n, p0, p1, alpha])

  const xRange = useHeldRange(fitRange([...chart.x, 100 * r.one.ci[0], 100 * r.one.ci[1]], [0, 1], 0.04))
  const yRange = useHeldRange(zeroRange([...chart.h0, ...chart.h1, chart.tick]))
  const build = useCallback(
    (fig: Figure) => {
      const c = 100 * chart.crit
      const [lo, hi] = [100 * r.one.ci[0], 100 * r.one.ci[1]]
      const cap = 0.25 * chart.lift
      return cartesian(
        [
          band([
            {
              name: 'reject $H_0$ (power)',
              x: chart.x,
              lower: chart.x.map(() => 0),
              upper: chart.tails,
              colour: t.tab1,
              opacity: 0.25,
            },
          ]),
          lines([
            { name: '$H_0$: no difference', x: chart.x, y: chart.h0, colour: t.tab0, width: 2 },
            { name: 'true lift', x: chart.x, y: chart.h1, colour: t.tab1, width: 2 },
            { x: [c, c, NaN, -c, -c], y: [0, chart.tick, NaN, 0, chart.tick], colour: t.muted, width: 1 },
            {
              x: [lo, lo, lo, hi, hi, hi],
              y: [chart.lift - cap, chart.lift + cap, chart.lift, chart.lift, chart.lift - cap, chart.lift + cap],
              colour: t.fg,
              width: 2,
            },
          ]),
          points([
            {
              name: 'one experiment',
              x: [100 * r.one.diff],
              y: [chart.lift],
              colour: t.fg,
              symbol: 'diamond',
              size: 10,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'observed B − A (percentage points)', limits: xRange },
          y: { label: 'density', limits: yRange },
        },
      )
    },
    [chart, r.one, xRange, yRange, t],
  )

  const power = zTestPower(p0, p1, n, alpha)
  const needed = p1 !== p0 ? requiredN(p0, p1, alpha, 0.8) : Infinity
  const significant = r.one.p < alpha

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One A/B test, and the thousands it could have been"
      caption="Curves: the sampling distribution of the observed difference B − A when there is no effect, and when the true lift is as set. The test rejects $H_0$ when the observed difference lands beyond the short vertical lines; the shaded area under the true-lift curve is the power. The diamond is one simulated experiment, and the horizontal bar through it is its 95% confidence interval. Change the seed to draw another experiment; power is also checked by simulating 400 of them."
      controls={
        <>
          <NumberField
            label="baseline rate $p_A$"
            value={baseline}
            onChange={(v) => set({ baseline: v })}
            min={0.01}
            max={0.5}
            step={0.005}
          />
          <NumberField
            label="true lift (percentage points)"
            value={lift}
            onChange={(v) => set({ lift: v })}
            min={-2}
            max={3}
            step={0.05}
          />
          <NumberField
            label="users per arm $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={1000}
            max={60000}
            step={250}
            integer
          />
          <NumberField
            label="significance level $\alpha$"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.01}
            max={0.2}
            step={0.01}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} step={1} integer />
        </>
      }
      readouts={[
        { label: 'A, B observed', value: `${pct(r.one.pa)}, ${pct(r.one.pb)}` },
        { label: 'B − A', value: pp(r.one.diff) },
        { label: '95% CI', value: `${pp(r.one.ci[0])} to ${pp(r.one.ci[1])}` },
        { label: 'z, p', value: `${formatNumber(r.one.z)}, ${formatNumber(r.one.p)}` },
        { label: 'decision', value: significant ? 'reject $H_0$' : 'no evidence of a difference' },
        { label: 'power, formula', value: `${(100 * power).toFixed(1)}%` },
        { label: 'power, simulated', value: `${(100 * r.simulatedPower).toFixed(1)}%` },
        { label: 'n per arm for 80% power', value: Number.isFinite(needed) ? needed.toLocaleString() : '—' },
      ]}
    >
      <ResponsiveChart aspect={720 / 320} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
