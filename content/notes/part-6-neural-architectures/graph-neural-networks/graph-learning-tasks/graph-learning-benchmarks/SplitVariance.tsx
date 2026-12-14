import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useSettled,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, mean as tensorMean, std } from 'omai-engine/tensor'
import { slotColour } from '../../_shared/graph-drawing'
import { drawBlockModel, homophilySweep, labelledSplit, viewAccuracies } from '../_shared/linear-node-models'

/** Panels 280 px high at a half-page width. */
const ASPECT = 352 / 280
const BLOCK = 100
const DEGREE = 6
const SIGNAL = 1
const GRID = Array.from({ length: 11 }, (_, i) => i / 10)

const mean = (xs: readonly number[]) => (xs.length === 0 ? NaN : item(tensorMean(xs)))
const sd = (xs: readonly number[]) => (xs.length < 2 ? 0 : item(std(xs, undefined, { ddof: 1 })))
const pct = (m: number, s: number) => `${(100 * m).toFixed(1)}% ± ${(100 * s).toFixed(1)}`

/** How much the accuracy of two node classifiers, and their difference, moves between random labelled splits. */
export function SplitVariance() {
  const { values: state, set } = useParams({ homophily: 0.6, perClass: 10, splits: 40, graphSeed: 1 })
  const { homophily, perClass, splits, graphSeed } = state
  const t = useTokens()

  // Both studies run once the inputs rest (a slider drag does not refit every frame); the last results stay drawn,
  // faded, meanwhile.
  const latestRuns = useMemo(
    () => ({ homophily, perClass, splits, graphSeed }),
    [homophily, perClass, splits, graphSeed],
  )
  const settledRuns = useSettled(latestRuns)
  const runs = useMemo(() => {
    const s = settledRuns
    const d = drawBlockModel(keyFromPath(0, 'benchmarks', s.graphSeed, 'graph'), {
      blockSize: BLOCK,
      degree: DEGREE,
      signal: SIGNAL,
      homophily: s.homophily,
    })
    const features: number[] = []
    const gcn: number[] = []
    for (let k = 0; k < s.splits; k++) {
      const acc = viewAccuracies(
        d,
        labelledSplit(new Generator(keyFromPath(0, 'benchmarks', s.graphSeed, 'split', k)), d.y, s.perClass),
      )
      features.push(acc.features)
      gcn.push(acc.gcn)
    }
    return { features, gcn, homophily: s.homophily }
  }, [settledRuns])
  const runsStale = settledRuns !== latestRuns

  const latestSweep = useMemo(() => ({ perClass }), [perClass])
  const settledSweep = useSettled(latestSweep)
  const sweep = useMemo(
    () =>
      homophilySweep({
        homophilies: GRID,
        setting: { blockSize: BLOCK, degree: DEGREE, signal: SIGNAL },
        perClass: settledSweep.perClass,
        seeds: 3,
      }),
    [settledSweep],
  )
  const sweepStale = settledSweep !== latestSweep

  const stats = useMemo(() => {
    const { features, gcn } = runs
    const gain = gcn.map((g, k) => g - features[k])
    return {
      features: { mean: mean(features), sd: sd(features) },
      gcn: { mean: mean(gcn), sd: sd(gcn) },
      gain: { mean: mean(gain), sd: sd(gain), min: Math.min(...gain), max: Math.max(...gain) },
      wins: gain.filter((g) => g > 0).length,
    }
  }, [runs])

  const buildSplits = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'equal accuracy', x: [0.4, 1], y: [0.4, 1], colour: t.muted, dash: 'dashed' }]),
          points([
            ...(runs.gcn.length > 0
              ? [
                  {
                    name: 'split',
                    x: runs.features,
                    y: runs.gcn,
                    colour: slotColour(t, 0),
                    opacity: runsStale ? 0.4 : 1,
                  },
                  {
                    name: 'split 1 (a fixed split)',
                    x: [runs.features[0]],
                    y: [runs.gcn[0]],
                    colour: t.fg,
                    symbol: 'emptyCircle',
                    size: 16,
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          title: `${runs.gcn.length} random splits at $h$ = ${formatNumber(runs.homophily)}`,
          aspect: 'equal',
          x: { label: 'accuracy, features only', limits: [0.4, 1] },
          y: { label: 'accuracy, GCN mean', limits: [0.4, 1] },
        },
      ),
    [runs, runsStale, t],
  )

  const buildGain = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'no gain', x: [0, 1], y: [0, 0], colour: t.muted, dash: 'dashed' },
            {
              name: 'mean gain',
              x: GRID,
              y: GRID.map((_, i) => sweep.gcn[i] - sweep.features[i]),
              colour: slotColour(t, 1),
              markers: true,
              opacity: sweepStale ? 0.4 : 1,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'gain of the GCN over features only',
          x: { label: 'edge homophily h', limits: [0, 1] },
          y: { label: 'GCN minus features-only accuracy', limits: [-0.35, 0.3] },
        },
      ),
    [sweep, sweepStale, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One split is not a benchmark"
      controls={
        <>
          <NumberField
            label="edge homophily $h$"
            value={homophily}
            onChange={(v) => set({ homophily: v })}
            min={0}
            max={1}
            step={0.01}
          />
          <NumberField
            label="labelled nodes per class"
            value={perClass}
            onChange={(v) => set({ perClass: v })}
            min={2}
            max={80}
            step={1}
            integer
            ladder={[5, 10, 20, 50]}
          />
          <NumberField
            label="random splits"
            value={splits}
            onChange={(v) => set({ splits: v })}
            min={5}
            max={200}
            step={1}
            integer
            ladder={[10, 40, 100]}
          />
          <NumberField
            label="graph seed"
            value={graphSeed}
            onChange={(v) => set({ graphSeed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
        </>
      }
      caption={`One two-class contextual stochastic block model with ${BLOCK} nodes per class, expected degree ${DEGREE} and edge homophily $h$, and many random choices of which nodes carry labels. For each split, two logistic regressions are fitted on the labelled nodes and tested on the rest: one on the node features alone, one on the mean over each node and its neighbours (a linear GCN layer). Left: one point per split, GCN accuracy against features-only accuracy; points above the diagonal are splits where the graph helped, and the ringed point is split 1, the one a paper with a single fixed split would report. Right: the mean gain of the GCN over the features-only model against homophily, averaged over three graphs; the gain is positive only at high homophily (and, by a sign flip, near $h = 0$). Drag the green vertical line or use the slider to set $h$; fewer labelled nodes widen the spread.`}
      readouts={[
        { label: 'features only, mean ± sd', value: pct(stats.features.mean, stats.features.sd) },
        { label: 'GCN mean, mean ± sd', value: pct(stats.gcn.mean, stats.gcn.sd) },
        {
          label: 'gain per split, from … to',
          value: `${(100 * stats.gain.min).toFixed(1)} … ${(100 * stats.gain.max).toFixed(1)} points`,
        },
        { label: 'splits where the GCN wins', value: `${stats.wins} of ${runs.gcn.length}` },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={ASPECT} build={buildSplits} />
        <ResponsiveChart
          className="min-w-0"
          aspect={ASPECT}
          build={buildGain}
          overlay={
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={homophily}
              onChange={(v) => set({ homophily: v })}
              min={0}
              max={1}
              step={0.01}
              label="$h$"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
