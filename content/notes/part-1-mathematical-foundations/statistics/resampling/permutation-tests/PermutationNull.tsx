import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, SeedInput, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { exponential, Generator, key, keyFromPath } from 'omai-engine/random'
import { histogram as binCounts, meanDifference, permutationTest } from 'omai-engine/stats'
import { ttestInd } from 'omai-engine/stats/tests'
import { toFlat } from 'omai-engine/tensor'

type Shape = 'normal' | 'skewed'

const SHAPES: { value: Shape; label: string }[] = [
  { value: 'normal', label: 'normal' },
  { value: 'skewed', label: 'skewed (exponential)' },
]

const BINS = 41

/**
 * Two samples of size n; group B is shifted by δ. The permutation null is the distribution of the difference in means
 * over random relabellings of the pooled data; the p-value counts relabellings at least as extreme as the observed one.
 */
export function PermutationNull() {
  const tokens = useTokens()
  const { values, set } = useParams({ delta: 1, n: 8, perms: 2000, shape: 'skewed' as Shape, seed: 3 })

  const r = useMemo(() => {
    // Group A, then group B shifted by δ: standard normal, or exponential with rate 1 shifted to mean 0.
    const g = new Generator(keyFromPath(0, values.seed))
    const draw = (): number[] =>
      values.shape === 'normal'
        ? toFlat(g.normal([values.n]))
        : toFlat(exponential(g.nextKey(), [values.n])).map((v) => v - 1)
    const a = draw()
    const b = draw().map((v) => v + values.delta)
    // The difference in means B − A over random relabellings of the pooled data. When there are no more distinct
    // relabellings than the permutation budget, omai enumerates them all: the exact null.
    const test = permutationTest([b, a], meanDifference, { nResamples: values.perms, key: key(values.seed) })
    const obs = test.statistic
    const diffs = toFlat(test.nullDistribution)
    const isExtreme = (d: number) => Math.abs(d) >= Math.abs(obs) - 1e-12
    const extreme = diffs.filter(isExtreme).length
    // The share at least as extreme in either direction, counting the observed labelling (already among the
    // enumerated ones in the exact case).
    const pPerm = test.exact ? extreme / diffs.length : (extreme + 1) / (diffs.length + 1)
    const pWelch = ttestInd(b, a, { equalVar: false }).pValue

    const span = Math.max(Math.abs(obs), ...diffs.map(Math.abs)) * 1.05
    const width = (2 * span) / BINS
    // Both parts are scaled by the whole null's size, so together they integrate to one.
    const scale = 1 / (diffs.length * width)
    const inner = diffs.filter((d) => !isExtreme(d))
    const tail = diffs.filter(isExtreme)
    const all = toFlat(binCounts(diffs, { bins: BINS, range: [-span, span] }).counts)
    const top = Math.max(...all) * scale
    return { obs, pPerm, pWelch, inner, tail, scale, span, top }
  }, [values.n, values.delta, values.perms, values.shape, values.seed])

  const build = useCallback(
    (fig: Figure) => {
      const part = (xs: number[], name: string, colour: string) =>
        xs.length > 0
          ? [
              histogram(xs, {
                bins: BINS,
                range: [-r.span, r.span],
                weights: xs.map(() => r.scale),
                name,
                colour,
              }),
            ]
          : []
      return cartesian(
        [
          ...part(r.inner, 'permutation null', tokens.tab0),
          ...part(r.tail, 'at least as extreme', tokens.tab1),
          lines([
            { name: 'observed difference', x: [r.obs, r.obs], y: [0, r.top * 1.1], colour: tokens.fg },
            {
              name: 'mirror of observed',
              x: [-r.obs, -r.obs],
              y: [0, r.top * 1.1],
              colour: tokens.fg,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'difference in means (B − A)', limits: [-r.span, r.span] },
          y: { label: 'density', limits: [0, r.top * 1.15] },
        },
      )
    },
    [r, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The permutation null distribution"
      caption="Two groups of size $n$, the second shifted by $\delta$. Each permutation reassigns the pooled observations to the two groups at random and recomputes the difference in means. Under the null hypothesis every assignment is equally likely, so the histogram is the exact reference distribution up to Monte Carlo error. The p-value is the fraction of permutations at least as extreme as the observed difference (in either direction), counting the observed labelling itself. With skewed data and small $n$ it can differ from Welch's $t$-test, which relies on approximate normality."
      controls={
        <>
          <NumberField
            label="shift δ"
            value={values.delta}
            onChange={(v) => set({ delta: v })}
            min={0}
            max={2}
            step={0.1}
          />
          <NumberField
            label="size of each group n"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={3}
            max={40}
            step={1}
            integer
          />
          <NumberField
            label="permutations"
            value={values.perms}
            onChange={(v) => set({ perms: v })}
            min={200}
            max={10000}
            step={200}
            integer
          />
          <Choice label="data" value={values.shape} options={SHAPES} onChange={(v) => set({ shape: v })} width="auto" />
          <SeedInput value={values.seed} onChange={(v) => set({ seed: v })} />
        </>
      }
      readouts={[
        { label: 'observed difference', value: formatNumber(r.obs) },
        { label: 'permutation p', value: formatNumber(r.pPerm) },
        { label: 'Welch t-test p', value: formatNumber(r.pWelch) },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
