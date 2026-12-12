import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { binomial } from 'omai-engine/dists'
import { item, toFlat } from 'omai-engine/tensor'

/** P(S = k) for S ~ Binomial(n, p), at every count in ks. */
const binomialPmf = (ks: number[], n: number, p: number) => toFlat(binomial(n, p).prob(ks))
/** P(S ≥ k) for S ~ Binomial(n, p). */
const binomialUpper = (k: number, n: number, p: number) => item(binomial(n, p).sf(k - 1))

const P0 = 0.01

/** Bars at whole counts: one bin of width 0.8 around each count, with empty gaps between them. */
const barBins = (ks: readonly number[]): number[] => ks.flatMap((k) => [k - 0.4, k + 0.4])

/** An upper axis limit that grows with the data and never shrinks. */
function useHeldTop(peak: number): number {
  const [held, setHeld] = useState(peak)
  if (peak > held) setHeld(peak)
  return Math.max(held, peak)
}

/**
 * The quality-control test of H₀: p = 1% against H₁: p > 1%. S ~ Binom(n, p) counts defects; the critical value c is
 * the smallest count whose upper tail under H₀ is at most α.
 */
export function CriticalRegion() {
  const tokens = useTokens()
  const { values, set } = useParams({ n: 200, alpha: 0.05, p1: 0.02 })

  const result = useMemo(() => {
    let c = 0
    while (binomialUpper(c, values.n, P0) > values.alpha) c++
    const top = Math.ceil(values.n * values.p1 + 4 * Math.sqrt(values.n * values.p1 * (1 - values.p1)) + 4)
    const ks = Array.from({ length: top + 1 }, (_, k) => k)
    const kept = ks.filter((k) => k < c)
    const rejected = ks.filter((k) => k >= c)
    const null0 = binomialPmf(ks, values.n, P0)
    const alt = binomialPmf(ks, values.n, values.p1)
    return {
      c,
      ks,
      top,
      kept,
      rejected,
      keptP: kept.map((k) => null0[k] ?? 0),
      rejectedP: rejected.map((k) => null0[k] ?? 0),
      alt,
      peak: Math.max(...null0, ...alt),
      size: binomialUpper(c, values.n, P0),
      power: binomialUpper(c, values.n, values.p1),
    }
  }, [values.n, values.alpha, values.p1])

  const xTop = useHeldTop(result.top)
  const yTop = useHeldTop(result.peak)
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(result.kept.length > 0
            ? [
                histogram(result.kept, {
                  bins: barBins(result.kept),
                  weights: result.keptP,
                  name: 'H₀ pmf, do not reject',
                  colour: tokens.muted,
                }),
              ]
            : []),
          ...(result.rejected.length > 0
            ? [
                histogram(result.rejected, {
                  bins: barBins(result.rejected),
                  weights: result.rejectedP,
                  name: 'H₀ pmf, reject',
                  colour: tokens.tab0,
                }),
              ]
            : []),
          lines([{ name: 'H₁ pmf', x: result.ks, y: result.alt, colour: tokens.tab1, dash: 'dashed' }]),
        ],
        {
          figure: fig,
          x: { label: 'defects S', limits: [-0.5, xTop + 0.5] },
          y: { label: 'probability', limits: [0, yTop * 1.06] },
        },
      ),
    [result, xTop, yTop, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Critical region for a defect rate"
      caption="Grey and blue bars are the distribution of the defect count S when the defect rate is 1%. The blue bars, S ≥ c, form the critical region: its total probability is the size of the test, at most α. The dashed line is the distribution of S under an alternative defect rate. Its mass over the critical region is the power."
      controls={
        <>
          <NumberField
            label="items inspected n"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={1500}
            step={10}
            integer
          />
          <NumberField
            label="significance level α"
            value={values.alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.01}
            max={0.2}
            step={0.01}
          />
          <NumberField
            label="alternative defect rate"
            value={values.p1}
            onChange={(v) => set({ p1: v })}
            min={0.011}
            max={0.06}
            step={0.001}
            format={(v) => `${(100 * v).toFixed(1)}%`}
          />
        </>
      }
      readouts={[
        { label: 'critical value c', value: result.c },
        { label: 'size P₀(S ≥ c)', value: formatNumber(result.size) },
        { label: 'power P₁(S ≥ c)', value: formatNumber(result.power) },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
