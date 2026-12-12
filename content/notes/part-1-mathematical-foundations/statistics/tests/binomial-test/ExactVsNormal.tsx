import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { binomial, normal } from 'omai-engine/dists'
import { ndtr } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'

/** Bars at whole counts: one bin of width 0.8 around each count, with empty gaps between them. */
const barBins = (ks: readonly number[]): number[] => ks.flatMap((k) => [k - 0.4, k + 0.4])

/** An upper axis limit that grows with the data and never shrinks. */
function useHeldTop(peak: number): number {
  const [held, setHeld] = useState(peak)
  if (peak > held) setHeld(peak)
  return Math.max(held, peak)
}

/**
 * Two-sided binomial test of H₀: p = p₀ for s successes in n trials. The exact p-value sums the probabilities of all
 * outcomes no more likely than s; the normal approximation is shown with and without the continuity correction.
 */
export function ExactVsNormal() {
  const tokens = useTokens()
  const { values, set } = useParams({ n: 20, p0: 0.5, s: 15 })
  const s = Math.min(values.s, values.n)

  const result = useMemo(() => {
    const ks = Array.from({ length: values.n + 1 }, (_, k) => k)
    const pmf = toFlat(binomial(values.n, values.p0).prob(ks))
    // A small tolerance keeps outcomes with equal probability (by symmetry) on the same side.
    const extreme = ks.filter((k) => pmf[k] <= pmf[s] * (1 + 1e-9))
    const rest = ks.filter((k) => pmf[k] > pmf[s] * (1 + 1e-9))
    const exact = Math.min(
      1,
      extreme.reduce((a, k) => a + pmf[k], 0),
    )
    const mean = values.n * values.p0
    const sd = Math.sqrt(values.n * values.p0 * (1 - values.p0))
    const gap = Math.abs(s - mean)
    const plain = 2 * (1 - item(ndtr(gap / sd)))
    const corrected = Math.min(1, 2 * (1 - item(ndtr(Math.max(gap - 0.5, 0) / sd))))
    const grid = linspace(-0.5, values.n + 0.5, 300)
    const xs = toFlat(grid)
    const approx = toFlat(normal(mean, sd).prob(grid))
    return {
      rest,
      restP: rest.map((k) => pmf[k]),
      extreme,
      extremeP: extreme.map((k) => pmf[k]),
      xs,
      approx,
      peak: Math.max(...pmf, ...approx),
      exact,
      plain,
      corrected,
    }
  }, [values.n, s, values.p0])

  const xTop = useHeldTop(values.n)
  const yTop = useHeldTop(result.peak)
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(result.rest.length > 0
            ? [
                histogram(result.rest, {
                  bins: barBins(result.rest),
                  weights: result.restP,
                  name: 'less extreme than s',
                  colour: tokens.muted,
                }),
              ]
            : []),
          histogram(result.extreme, {
            bins: barBins(result.extreme),
            weights: result.extremeP,
            name: 'at least as extreme as s',
            colour: tokens.tab0,
          }),
          lines([{ name: 'normal approximation', x: result.xs, y: result.approx, colour: tokens.tab1 }]),
        ],
        {
          figure: fig,
          x: { label: 'successes', limits: [-0.5, xTop + 0.5] },
          y: { label: 'probability', limits: [0, yTop * 1.06] },
        },
      ),
    [result, xTop, yTop, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Exact binomial p-value and its normal approximation"
      caption="Bars are the binomial distribution of the number of successes under H₀. The exact two-sided p-value adds up the coloured bars, the outcomes no more likely than the one observed. The normal curve approximates the bars; shifting the cut-off by half a bar, the continuity correction, matches the area of the bars much better. Drag the line labelled s to change the observed count."
      controls={
        <>
          <NumberField
            label="trials n"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={5}
            max={100}
            step={1}
            integer
          />
          <NumberField
            label="null proportion p₀"
            value={values.p0}
            onChange={(v) => set({ p0: v })}
            min={0.05}
            max={0.95}
            step={0.05}
          />
          <NumberField
            label="successes s"
            value={values.s}
            onChange={(v) => set({ s: v })}
            min={0}
            max={100}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'exact p', value: formatNumber(result.exact) },
        { label: 'normal p', value: formatNumber(result.plain) },
        { label: 'normal p, continuity-corrected', value: formatNumber(result.corrected) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            axis="x"
            value={s}
            onChange={(x) => set({ s: Math.min(values.n, Math.max(0, Math.round(x))) })}
            min={0}
            max={values.n}
            step={1}
            label="s"
          />
        }
      />
    </FigureFrame>
  )
}
