import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import palette from '@design/palette.json'
import { consensusData, consensusSweep, sortedByLabels } from '../_shared/consensus'

const KS = [2, 3, 4, 5, 6]

/**
 * Consensus clustering of four blobs, two of them close together: the consensus matrix at the chosen k with points
 * sorted by consensus cluster, and the proportion of ambiguous pairs at every k.
 */
export function ConsensusMatrix() {
  const t = useTokens()
  const { values, set } = useParams({ k: 4, runs: 100, fraction: 0.8, seed: 0 })
  const data = useMemo(() => consensusData(values.seed), [values.seed])
  const sweep = useMemo(
    () => consensusSweep(data.x, data.y, KS, values.runs, values.fraction, values.seed),
    [data, values.runs, values.fraction, values.seed],
  )
  const at = sweep[Math.max(0, KS.indexOf(values.k))]
  const sorted = useMemo(() => sortedByLabels(at.mat, at.labels), [at])

  const buildMatrix = useCallback(
    (fig: Figure) => {
      const n = sorted.length
      return cartesian(
        [
          heatmap(sorted, {
            x: [0.5, n - 0.5],
            y: [0.5, n - 0.5],
            ramp: palette.sequential,
            range: [0, 1],
            smooth: 'cells',
            label: 'share of runs together',
          }),
        ],
        {
          figure: fig,
          aspect: 'equal',
          title: `consensus matrix, $k = ${values.k}$`,
          x: { label: 'point (sorted by consensus cluster)', limits: [0, n] },
          y: { label: 'point', limits: [0, n] },
        },
      )
    },
    [sorted, values.k],
  )

  const buildSweep = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'ambiguous pairs',
              x: KS,
              y: sweep.map((s) => s.ambiguous),
              colour: t.tab0,
              width: 2,
              markers: true,
            },
          ]),
          points([{ name: 'chosen $k$', x: [values.k], y: [at.ambiguous], colour: t.fg, symbol: 'diamond', size: 12 }]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'number of clusters $k$', limits: [1.6, 6.4] },
          y: {
            label: 'proportion of ambiguous pairs',
            limits: [0, Math.max(0.3, ...sweep.map((s) => s.ambiguous)) * 1.1],
          },
        },
      ),
    [sweep, at, values.k, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Consensus clustering: how often pairs stay together"
      caption={`120 points in four Gaussian blobs of 30, two of them close together. k-means runs ${values.runs} times, each on a random ${Math.round(values.fraction * 100)}% of the points, and the consensus matrix records for each pair the share of runs that put it in one cluster, among the runs that sampled both. Left: the matrix $M$ at the chosen $k$, with points sorted by the consensus partition (average linkage on $1 - M$); clean blocks of 1 on a background of 0 mean the clusters recur in every run. Right: the proportion of pairs whose share lies strictly between 0.1 and 0.9, at each $k$ (blue), with the chosen $k$ as an ink diamond; drag the vertical line to choose $k$. The most stable $k$ is 3, because the two close blobs are merged in nearly every run at $k = 3$ and split inconsistently at $k = 4$.`}
      controls={
        <div className="flex flex-wrap items-end gap-3">
          <NumberField
            label="clusters $k$"
            value={values.k}
            onChange={(v) => set({ k: v })}
            min={2}
            max={6}
            integer
            ladder={KS}
          />
          <NumberField
            label="runs $H$"
            value={values.runs}
            onChange={(v) => set({ runs: v })}
            min={5}
            max={400}
            integer
            ladder={[20, 50, 100, 200]}
          />
          <NumberField
            label="subsample fraction"
            value={values.fraction}
            onChange={(v) => set({ fraction: v })}
            min={0.3}
            max={1}
            step={0.05}
            ladder={[0.5, 0.8, 1]}
          />
          <NumberField
            label="data seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={99}
            integer
          />
        </div>
      }
      readouts={[
        { label: 'ambiguous pairs at k', value: at.ambiguous.toFixed(3) },
        { label: 'ARI of the consensus partition', value: at.ari.toFixed(2) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart square build={buildMatrix} />
        <ResponsiveChart
          square
          build={buildSweep}
          overlay={
            <DraggableLine
              colour={t.tab1}
              axis="x"
              value={values.k}
              onChange={(x) => set({ k: Math.min(6, Math.max(2, Math.round(x))) })}
              min={2}
              max={6}
              step={1}
              label="$k$"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
