import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { compareAlgorithms } from 'omai-engine/learn/model-selection'
import { keyFromPath, normal, uniform } from 'omai-engine/random'
import { wilcoxon } from 'omai-engine/stats/tests'
import { toFlat } from 'omai-engine/tensor'

const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')
const NAMES = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']

type Interval = { from: readonly [number, number]; to: readonly [number, number] }
/** Horizontal intervals as one curve, broken between them. */
const intervalCurve = (set: readonly Interval[]) => ({
  x: set.flatMap((s) => [s.from[0], s.to[0], NaN]),
  y: set.flatMap((s) => [s.from[1], s.to[1], NaN]),
})

/**
 * Friedman's test and the Nemenyi critical difference on simulated accuracies of k algorithms over N data sets, each
 * algorithm drawn at its average rank with an interval of half the critical difference.
 */
export function CriticalDifference() {
  const tk = useTokens()
  const [N, setN] = useState(20)
  const [k, setK] = useState(5)
  const [spread, setSpread] = useState(0.03)
  const [noise, setNoise] = useState(0.03)
  const [alpha, setAlpha] = useState(0.05)
  const [seed, setSeed] = useState(2)
  const view = useMemo(() => {
    const root = `comparing/critical-difference/${seed}`
    // Each data set has its own difficulty; algorithm j adds a fixed offset; each score has its own noise.
    const base = toFlat(uniform(keyFromPath(0, root, 'base'), [N], { low: 0.6, high: 0.95 }))
    const eps = toFlat(normal(keyFromPath(0, root, 'noise'), [N, k]))
    const offsets = NAMES.slice(0, k).map((_, j) => (k === 1 ? 0 : (spread * j) / (k - 1)))
    const scores = Array.from({ length: N }, (_, i) => offsets.map((o, j) => base[i] + o + noise * eps[i * k + j]))
    // Ranks within each data set (1 for the highest accuracy), Friedman's test with the Iman-Davenport F, and the
    // Nemenyi critical difference at level alpha.
    const comparison = compareAlgorithms(scores, { alpha })
    const friedman = { ...comparison.friedman, imanDavenport: comparison.imanDavenport }
    const ranks = [...comparison.averageRanks]
    const cd = comparison.criticalDifference
    const order = ranks.map((_, j) => j).sort((a, b) => ranks[a] - ranks[b])
    const [best, second] = order
    const signedRank = wilcoxon(
      scores.map((r) => r[best]),
      scores.map((r) => r[second]),
    )
    const labels = order.map((j) => `${NAMES[j]} +${(offsets[j] * 100).toFixed(1)}`)
    const position = order.map((_, row) => row)
    const differsFromBest = order.map((j) => ranks[j] - ranks[best] >= cd)
    const interval = (row: number) => ({
      from: [ranks[order[row]] - cd / 2, row] as const,
      to: [ranks[order[row]] + cd / 2, row] as const,
    })
    return {
      friedman,
      cd,
      labels,
      rankOf: order.map((j) => ranks[j]),
      position,
      same: position.filter((r) => !differsFromBest[r]).map(interval),
      differ: position.filter((r) => differsFromBest[r]).map(interval),
      wilcoxon: signedRank,
      pair: `${NAMES[best]} vs ${NAMES[second]}`,
    }
  }, [N, k, spread, noise, alpha, seed])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...(view.same.length > 0
              ? [{ name: 'not different from the best', ...intervalCurve(view.same), colour: tk.tab0, width: 6 }]
              : []),
            ...(view.differ.length > 0
              ? [{ name: 'worse than the best', ...intervalCurve(view.differ), colour: tk.tab1, width: 6 }]
              : []),
          ]),
          points([{ name: 'average rank', x: view.rankOf, y: view.position, colour: tk.fg, size: 7 }]),
        ],
        {
          figure: fig,
          x: { label: 'average rank (1 = best)', limits: [0.5, k + 0.5] },
          y: {
            limits: [-0.5, view.labels.length - 0.5],
            inverse: true,
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? (view.labels[v] ?? '') : ''),
          },
        },
      ),
    [view, k, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Average ranks and the critical difference"
      caption={`Simulated accuracies of k algorithms on N data sets. Each data set has its own base accuracy, drawn between 0.60 and 0.95; algorithm j adds a fixed true offset, spread evenly from 0 to the chosen spread, and every score gets independent Gaussian noise. Within each data set the algorithms are ranked, 1 for the highest accuracy, and the dots are the average ranks. Each bar has half the Nemenyi critical difference on either side, so two algorithms differ significantly exactly when their bars do not overlap. Bars in the second colour differ from the best-ranked algorithm. Each label gives the algorithm's true offset in points of accuracy, the ground truth the ranks try to recover.`}
      controls={
        <>
          <NumberField
            label="data sets N"
            value={N}
            onChange={setN}
            min={3}
            max={100}
            integer
            ladder={[10, 20, 50]}
            slider={false}
          />
          <NumberField
            label="algorithms k"
            value={k}
            onChange={setK}
            min={2}
            max={8}
            integer
            ladder={[3, 5, 8]}
            slider={false}
          />
          <NumberField
            label="true spread of accuracy"
            value={spread}
            onChange={setSpread}
            min={0}
            max={0.2}
            ladder={[0, 0.03, 0.08]}
            slider={false}
          />
          <NumberField
            label="noise per score"
            value={noise}
            onChange={setNoise}
            min={0.001}
            max={0.2}
            ladder={[0.01, 0.03, 0.06]}
            slider={false}
          />
          <NumberField
            label="level α"
            value={alpha}
            onChange={setAlpha}
            min={0.01}
            max={0.2}
            ladder={[0.05, 0.1]}
            slider={false}
          />
          <NumberField label="draw" value={seed} onChange={setSeed} min={1} max={999} integer slider={false} />
        </>
      }
      readouts={[
        { label: 'Friedman χ²_F', value: fmt(view.friedman.statistic) },
        { label: 'Friedman p', value: fmt(view.friedman.pValue) },
        { label: 'Iman–Davenport F_F', value: fmt(view.friedman.imanDavenport.statistic) },
        { label: 'Iman–Davenport p', value: fmt(view.friedman.imanDavenport.pValue) },
        { label: 'Nemenyi critical difference', value: fmt(view.cd) },
        { label: `Wilcoxon, ${view.pair}: p`, value: fmt(view.wilcoxon.pValue) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
