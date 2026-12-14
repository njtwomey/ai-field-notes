import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { categoricalStudy } from '../_shared/missing'

/** Binary splits of a categorical feature: levels ordered by their class-1 fraction, and every prefix of that order. */
export function CategoricalSplits() {
  const t = useTokens()
  const { values, set } = useParams({ levels: 8, n: 300, seed: 1 })
  const { levels, n, seed } = values
  const study = useMemo(() => categoricalStudy({ levels, n, seed }), [levels, n, seed])

  const view = useMemo(() => {
    const ranks = study.order.map((_, k) => k + 1)
    const cuts = study.prefix.map((_, k) => k + 1.5)
    let best = 0
    study.prefix.forEach((v, k) => {
      if (v > study.prefix[best]) best = k
    })
    return { ranks, cuts, best }
  }, [study])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(view.ranks, {
            bins: view.ranks.flatMap((k) => [k - 0.4, k + 0.4]),
            weights: study.order.map((c) => study.rates[c]),
            name: 'fraction of class 1 in the level',
            colour: t.tab0,
          }),
          lines([
            {
              name: 'Gini decrease × 5 of: first $k$ levels | rest',
              x: view.cuts,
              y: study.prefix.map((v) => 5 * v),
              colour: t.tab2,
              width: 2,
            },
          ]),
          points([
            {
              name: 'best split (exhaustive search agrees)',
              x: [view.cuts[view.best]],
              y: [5 * study.prefix[view.best]],
              colour: t.fg,
              symbol: 'diamond',
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'level, sorted by fraction of class 1', limits: [0.4, levels + 0.6] },
          y: { label: 'fraction of class 1;  5 × Gini decrease', limits: [0, 1] },
        },
      ),
    [view, study, levels, t],
  )

  const left = study.order.slice(0, view.best + 1)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Splitting a categorical feature"
      caption={`A feature with ${levels} equally likely levels over ${n} rows; each level has its own probability of class 1, drawn uniformly from [0.05, 0.95]. Blue bars: the levels sorted by their observed fraction of class 1. Green line: the Gini decrease (scaled by 5) of the split that sends the first $k$ sorted levels left and the rest right; there are only ${levels - 1} such splits. The ink diamond marks the best of them. An exhaustive search over all ${2 ** (levels - 1) - 1} binary partitions of the levels finds the same best decrease, as the theorem for two classes and squared error guarantees, and so does omai's split search with the feature declared categorical. The readouts compare the best split a tree can make when the levels are one-hot encoded (one level against the rest) or coded as integers in arbitrary order (a threshold on the codes).`}
      controls={
        <>
          <NumberField
            label="levels $K$"
            value={levels}
            onChange={(v) => set({ levels: v })}
            min={2}
            max={12}
            step={1}
            integer
            ladder={[3, 8, 12]}
          />
          <NumberField
            label="rows"
            value={n}
            onChange={(v) => set({ n: v })}
            min={50}
            max={2000}
            step={50}
            integer
            ladder={[100, 300, 1000]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={50} step={1} integer />
        </>
      }
      readouts={[
        { label: `best of ${levels - 1} sorted prefixes`, value: formatNumber(study.prefix[view.best] ?? Number.NaN) },
        { label: `best of ${study.exhaustive.checked} subsets`, value: formatNumber(study.exhaustive.decrease) },
        { label: "omai's categorical split", value: formatNumber(study.engine.decrease) },
        { label: 'one level against the rest', value: formatNumber(study.oneVsRest) },
        { label: 'threshold on integer codes', value: formatNumber(study.ordinal) },
        { label: 'levels sent left (codes)', value: left.join(', ') },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}
