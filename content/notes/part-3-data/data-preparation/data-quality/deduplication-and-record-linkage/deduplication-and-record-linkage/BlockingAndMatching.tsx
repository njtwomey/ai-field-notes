import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { normal } from 'omai-engine/dists'
import { toFlat } from 'omai-engine/tensor'

export function BlockingAndMatching() {
  const { values, set } = useParams({ windowSize: 5, fieldCount: 4, tLower: -2, tUpper: 6 })
  const { windowSize, fieldCount, tLower, tUpper } = values

  // Total dataset size N = 1000 records -> all pairs = N(N-1)/2 = 499,500
  const totalRecords = 1000
  const allPairs = (totalRecords * (totalRecords - 1)) / 2

  // Sorted neighborhood blocking: candidate pairs approx N * w
  const candidatePairs = Math.min(allPairs, totalRecords * windowSize)
  const reductionRatio = 1 - candidatePairs / allPairs
  // Pair completeness rises with window size
  const pairCompleteness = 1 - Math.exp(-0.4 * windowSize)

  // Fellegi-Sunter log-likelihood ratio distributions for Matches (M) and Non-matches (U)
  // Non-matches centre around -2 * fields, Matches centre around +3 * fields
  const meanU = -1.8 * fieldCount
  const sdU = Math.sqrt(fieldCount) * 1.2
  const meanM = 2.4 * fieldCount
  const sdM = Math.sqrt(fieldCount) * 1.5

  const densityCurves = useMemo(() => {
    const xs = Array.from({ length: 181 }, (_, i) => -20 + i * 0.25)
    return { xs, densityU: toFlat(normal(meanU, sdU).prob(xs)), densityM: toFlat(normal(meanM, sdM).prob(xs)) }
  }, [meanU, sdU, meanM, sdM])

  const lowerBound = Math.min(tLower, tUpper - 0.5)
  const upperBound = Math.max(tUpper, lowerBound + 0.5)

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'non-matches (U)', x: densityCurves.xs, y: densityCurves.densityU, colour: t.tab0, width: 2 },
            { name: 'matches (M)', x: densityCurves.xs, y: densityCurves.densityM, colour: t.tab1, width: 2 },
            {
              name: '$T_\\lambda$ boundary',
              x: [lowerBound, lowerBound],
              y: [0, 0.25],
              colour: t.tab0,
              dash: 'dashed',
              width: 2,
            },
            {
              name: '$T_\\mu$ boundary',
              x: [upperBound, upperBound],
              y: [0, 0.25],
              colour: t.tab1,
              dash: 'dashed',
              width: 2,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'distributions of match weight for non-matches and matches',
          x: { label: 'Fellegi-Sunter match weight $R$', limits: [-18, 22] },
          y: { label: 'density', limits: [0, 0.25] },
        },
      ),
    [densityCurves, lowerBound, upperBound, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Candidate blocking and the Fellegi-Sunter decision rule"
      caption="Blocking compares a record only with the records within a window $w$ of it in sorted key order, which cuts the $N(N - 1)/2$ pairs of $N = 1000$ records to about $Nw$ candidates. Each candidate pair is scored by its Fellegi-Sunter match weight $R = \sum_k w_k$, summed over the comparison fields. The chart shows the distribution of $R$ for non-matches (blue) and matches (orange), which separate further as fields are added. Pairs with $R \le T_\lambda$ are non-matches, pairs with $R \ge T_\mu$ are matches, and pairs in between go to clerical review. Drag the two dashed thresholds, $T_\lambda$ (blue) and $T_\mu$ (orange)."
      controls={
        <>
          <NumberField
            label="blocking window $w$"
            value={values.windowSize}
            onChange={(v) => set({ windowSize: v })}
            min={1}
            max={20}
            step={1}
            integer
          />
          <NumberField
            label="comparison fields"
            value={values.fieldCount}
            onChange={(v) => set({ fieldCount: v })}
            min={2}
            max={8}
            step={1}
            integer
          />
          <NumberField
            label="lower threshold $T_\lambda$"
            value={values.tLower}
            onChange={(v) => set({ tLower: v })}
            min={-10}
            max={5}
            step={0.5}
          />
          <NumberField
            label="upper threshold $T_\mu$"
            value={values.tUpper}
            onChange={(v) => set({ tUpper: v })}
            min={0}
            max={15}
            step={0.5}
          />
        </>
      }
      readouts={[
        { label: 'pair reduction', value: `${(reductionRatio * 100).toFixed(1)}%` },
        { label: 'pair completeness', value: `${(pairCompleteness * 100).toFixed(1)}%` },
        { label: 'lower threshold $T_\\lambda$', value: lowerBound.toFixed(1) },
        { label: 'upper threshold $T_\\mu$', value: upperBound.toFixed(1) },
      ]}
    >
      <ResponsiveChart
        aspect={2}
        narrowAspect={1.4}
        build={build}
        overlay={
          <>
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={lowerBound}
              onChange={(x) => set({ tLower: Math.min(x, upperBound - 0.5) })}
              min={-10}
              max={5}
              step={0.5}
              label="$T_\lambda$"
            />
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={upperBound}
              onChange={(x) => set({ tUpper: Math.max(x, lowerBound + 0.5) })}
              min={0}
              max={15}
              step={0.5}
              label="$T_\mu$"
            />
          </>
        }
      />
    </FigureFrame>
  )
}
