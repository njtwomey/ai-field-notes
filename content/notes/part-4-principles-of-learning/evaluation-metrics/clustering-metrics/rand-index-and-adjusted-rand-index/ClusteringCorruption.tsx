import { useCallback, useMemo } from 'react'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { scores, type Scores } from '../_shared/partitions'

type Mode = 'noise' | 'merge' | 'split'
const MODES: { value: Mode; label: string }[] = [
  { value: 'noise', label: 'random labels' },
  { value: 'merge', label: 'merge two clusters' },
  { value: 'split', label: 'split a cluster' },
]

const N = 90
const CENTRES = [
  [-2, 0],
  [2, 0],
  [0, 3],
]
const LEVELS = toFlat(linspace(0, 1, 21))
const SHOWN: { key: keyof Scores; name: string; slot: number }[] = [
  { key: 'rand', name: 'Rand index', slot: 0 },
  { key: 'ari', name: 'adjusted Rand', slot: 1 },
  { key: 'ami', name: 'adjusted mutual information', slot: 2 },
  { key: 'vMeasure', name: 'V-measure (= NMI)', slot: 3 },
  { key: 'fmi', name: 'Fowlkes–Mallows', slot: 4 },
]
const GROUP_NAMES = ['cluster 1', 'cluster 2', 'cluster 3', 'cluster 4']
const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k] ?? t.fg

/**
 * A true clustering of three blobs, and a predicted clustering corrupted step by step: labels randomised, one cluster
 * absorbed by another, or one cluster split in two. Chance-corrected scores fall to about 0 for random labels; the Rand
 * index, V-measure and Fowlkes–Mallows do not.
 */
export function ClusteringCorruption() {
  const tk = useTokens()
  const { values, set } = useParams({ mode: 'noise' as Mode, level: 0.4, seed: 1 })
  const { mode, level, seed } = values

  const data = useMemo(() => {
    const g = new Generator(keyFromPath(0, seed))
    const truth = Array.from({ length: N }, (_, i) => i % 3)
    const pts = truth.map(
      (t) => [CENTRES[t][0] + 0.8 * item(g.normal([])), CENTRES[t][1] + 0.8 * item(g.normal([]))] as const,
    )
    // A fixed random order and random labels, so the corruption grows smoothly with the level.
    const order = toFlat(g.permutation(N))
    const randomLabel = toFlat(g.integers(0, 3, [N]))
    // Baseline: fully random labellings with three clusters, averaged.
    const baselines = Array.from({ length: 30 }, () => scores(truth, toFlat(g.integers(0, 3, [N]))))
    const baseline = Object.fromEntries(
      SHOWN.map((s) => [s.key, baselines.reduce((a, b) => a + b[s.key], 0) / baselines.length]),
    ) as Record<keyof Scores, number>
    return { truth, points: pts, order, randomLabel, baseline }
  }, [seed])

  const corrupt = useCallback(
    (f: number): number[] => {
      const pred = [...data.truth]
      if (mode === 'noise') {
        data.order.slice(0, Math.round(f * N)).forEach((i) => (pred[i] = data.randomLabel[i]))
      } else {
        const source = mode === 'merge' ? 1 : 0
        const members = data.order.filter((i) => data.truth[i] === source)
        // Merge: move part of cluster 2 into cluster 1. Split: move part of cluster 1 into a new cluster 4.
        members.slice(0, Math.round(f * members.length)).forEach((i) => (pred[i] = mode === 'merge' ? 0 : 3))
      }
      return pred
    },
    [data, mode],
  )

  const curves = useMemo(() => LEVELS.map((f) => scores(data.truth, corrupt(f))), [data, corrupt])
  const pred = useMemo(() => corrupt(level), [corrupt, level])
  const current = useMemo(() => scores(data.truth, pred), [data, pred])

  const buildScatter = useCallback(
    (fig: Figure) => {
      // One point set per predicted cluster, so each keeps its palette slot.
      const sets: PointSet[] = GROUP_NAMES.flatMap((name, k) => {
        const idx = pred.flatMap((c, i) => (c === k ? [i] : []))
        return idx.length === 0
          ? []
          : [
              {
                name,
                x: idx.map((i) => data.points[i][0]),
                y: idx.map((i) => data.points[i][1]),
                colour: slotColour(tk, k),
              },
            ]
      })
      return cartesian([points(sets)], {
        figure: fig,
        x: { label: 'x₁', limits: [-5, 5] },
        y: { label: 'x₂', limits: [-3, 6] },
      })
    },
    [pred, data, tk],
  )

  const buildScores = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            SHOWN.map((s) => ({
              name: s.name,
              x: LEVELS,
              y: curves.map((c) => c[s.key]),
              colour: slotColour(tk, s.slot),
              width: 2,
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'corruption level', limits: [0, 1] },
          y: { label: 'score', limits: [-0.1, 1.02] },
        },
      ),
    [curves, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Comparing clusterings as one degrades"
      caption="Left: the predicted clustering, coloured by its labels. Right: five scores against the true clustering as the corruption grows; drag the level. Fully random labels drive the adjusted Rand index and adjusted mutual information to about 0, as they are designed to; the Rand index stays near 0.56 and Fowlkes–Mallows near 0.33. V-measure is near 0 here, but its value for random labels grows with the number of clusters. Merging two clusters and splitting one hurt the scores differently: homogeneity falls under merges and completeness under splits. The bracketed values are averages over 30 fully random labellings."
      controls={
        <>
          <Select label="corruption" value={mode} options={MODES} onChange={(v) => set({ mode: v })} />
          <NumberField
            label="level"
            value={level}
            onChange={(v) => set({ level: v })}
            min={0}
            max={1}
            step={0.05}
            slider={false}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={20}
            step={1}
            integer
            slider={false}
            format={(v) => String(v)}
          />
        </>
      }
      readouts={[
        ...SHOWN.map((s) => ({
          label: `${s.name} (random)`,
          value: `${formatNumber(current[s.key])} (${formatNumber(data.baseline[s.key])})`,
        })),
        { label: 'homogeneity', value: formatNumber(current.homogeneity) },
        { label: 'completeness', value: formatNumber(current.completeness) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 320} build={buildScatter} />
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 320}
          build={buildScores}
          overlay={
            <DraggableLine
              axis="x"
              value={level}
              onChange={(x) => set({ level: Math.min(1, Math.max(0, x)) })}
              min={0}
              max={1}
              keyStep={0.05}
              label="corruption"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
