import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { contentStage } from '@/workers/stage'
import { NOISE_DIMS, type HighDimInput, type HighDimResult } from './highdim.stage'

const DIMS = NOISE_DIMS.map((p) => p + 2)
const TRUTH_SYMBOLS = ['circle', 'triangle'] as const

/** The grid dimension nearest to D on a log scale. */
function snap(d: number): number {
  const l = Math.log(Math.max(2, d))
  return DIMS.reduce((best, v) => (Math.abs(Math.log(v) - l) < Math.abs(Math.log(best) - l) ? v : best), DIMS[0])
}

/**
 * Two Gaussian clusters a fixed distance apart, padded with pure-noise coordinates: k-means on all coordinates
 * against k-means on two principal components, as the dimension grows.
 */
export function HighDimClusters() {
  const t = useTokens()
  const { values, set } = useParams({ delta: 4, perCluster: 100, repeats: 3, dim: 202 })
  const input: HighDimInput = useMemo(
    () => ({ delta: values.delta, perCluster: values.perCluster, repeats: values.repeats }),
    [values.delta, values.perCluster, values.repeats],
  )
  const stages = useMemo(
    () => [
      contentStage({
        name: 'clustering',
        module: 'clustering-in-high-dimensions/highdim',
        fn: 'highDimStudy',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<HighDimResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<HighDimResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const result = finished ?? last
  const at = Math.max(0, DIMS.indexOf(values.dim))
  const view = result?.views[at]

  const buildSweep = useCallback(
    (fig: Figure) => {
      const sel = result
        ? [
            {
              name: 'selected',
              x: [values.dim, values.dim],
              y: [result.ariRaw[at], result.ariPca[at]],
              colour: t.fg,
              symbol: 'diamond' as const,
              size: 10,
            },
          ]
        : []
      return cartesian(
        result
          ? [
              lines([
                {
                  name: '$k$-means on all $D$ coordinates',
                  x: result.dims,
                  y: result.ariRaw,
                  colour: t.tab0,
                  width: 2,
                  markers: true,
                },
                {
                  name: 'k-means on 2 principal components',
                  x: result.dims,
                  y: result.ariPca,
                  colour: t.tab1,
                  width: 2,
                  markers: true,
                },
              ]),
              points(sel),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'dimension $D$', scale: 'log', limits: [1.8, 1200] },
          y: { label: 'adjusted Rand index', limits: [-0.05, 1] },
        },
      )
    },
    [result, at, values.dim, t],
  )

  const buildScatter = useCallback(
    (fig: Figure) => {
      if (!view) return cartesian([], { figure: fig, x: { label: 'PC 1' }, y: { label: 'PC 2' } })
      const sets: PointSet[] = []
      for (const c of [0, 1])
        for (const g of [0, 1]) {
          const idx = view.raw.flatMap((l, i) => (l === c && view.truth[i] === g ? [i] : []))
          if (idx.length)
            sets.push({
              name: `k-means cluster ${c + 1}, true cluster ${g + 1}`,
              x: idx.map((i) => view.pcs[i][0]),
              y: idx.map((i) => view.pcs[i][1]),
              colour: c === 0 ? t.tab2 : t.tab3,
              symbol: TRUTH_SYMBOLS[g],
              size: 5,
            })
        }
      return cartesian([points(sets)], {
        figure: fig,
        legend: false,
        aspect: 'equal',
        title: `$D = ${values.dim}$: first two principal components`,
        x: { label: 'PC 1' },
        y: { label: 'PC 2' },
      })
    },
    [view, values.dim, t],
  )

  const theory = 1 + (values.delta * values.delta) / (2 * values.dim)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Irrelevant coordinates drown a fixed separation"
      caption={`Two Gaussian clusters of ${values.perCluster} points each, unit variance, with centres $\\Delta$ apart along one coordinate, padded with noise coordinates up to dimension $D$. Left: the adjusted Rand index (ARI) of $k$-means with all $D$ coordinates (blue) and of $k$-means on the first two principal components (orange), averaged over ${values.repeats} data sets; 1 is perfect recovery, 0 is chance. Drag the vertical line to choose $D$ (ink diamonds). Right: the data at that $D$ on its first two principal components, coloured by the $k$-means clusters on all coordinates (green and amber), with circles and triangles for the true clusters. As $D$ grows the separation stays fixed while every distance gains noise, so k-means fails first; PCA recovers the signal direction until the sample is too small for $D$.`}
      controls={
        <div className="flex flex-wrap items-end gap-3">
          <NumberField
            label="separation $\Delta$ (sd)"
            value={values.delta}
            onChange={(v) => set({ delta: v })}
            min={0.5}
            max={10}
            step={0.5}
            ladder={[2, 3, 4, 6]}
          />
          <NumberField
            label="points per cluster"
            value={values.perCluster}
            onChange={(v) => set({ perCluster: v })}
            min={20}
            max={400}
            integer
            ladder={[50, 100, 200]}
          />
          <NumberField
            label="data sets averaged"
            value={values.repeats}
            onChange={(v) => set({ repeats: v })}
            min={1}
            max={10}
            integer
            ladder={[1, 3, 5]}
          />
        </div>
      }
      readouts={[
        { label: 'dimension D', value: String(values.dim) },
        { label: 'ARI, all coordinates', value: result ? result.ariRaw[at].toFixed(2) : '…' },
        { label: 'ARI, 2 principal components', value: result ? result.ariPca[at].toFixed(2) : '…' },
        { label: 'between / within mean squared distance', value: result ? result.ratio[at].toFixed(3) : '…' },
        { label: '1 + Δ²/(2D)', value: theory.toFixed(3) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          square
          build={buildSweep}
          overlay={
            <DraggableLine
              colour={t.tab4}
              axis="x"
              value={values.dim}
              onChange={(x) => set({ dim: snap(x) })}
              min={DIMS[0]}
              max={DIMS[DIMS.length - 1]}
              label="dimension $D$"
            />
          }
        />
        <ResponsiveChart square build={buildScatter} />
      </div>
    </FigureFrame>
  )
}
