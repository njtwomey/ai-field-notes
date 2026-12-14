import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Choice } from 'omai-render/react'
import { contentStage } from '@/workers/stage'
import { COST_DATA_OPTIONS, COST_DIMS, COST_SIZES, LEAF_SIZE, type CostData } from '../_shared/range-query-cost'
import type { CostInput, CostResult } from './range-query-cost.stage'

const X_LIMITS: [number, number] = [100, 2500]
const Y_LIMITS: [number, number] = [2, 3000]

/**
 * Distance evaluations per DBSCAN range query against the number of points: a linear scan computes all n distances,
 * a KD tree only those in the leaves it cannot prune. The study runs in the worker.
 */
export function RangeQueryCost() {
  const t = useTokens()
  const { values, set } = useParams({ kind: 'blobs' as CostData, d: 2, minPts: 5 })
  const input: CostInput = useMemo(
    () => ({ kind: values.kind, d: values.d, minPts: values.minPts }),
    [values.kind, values.d, values.minPts],
  )
  const stages = useMemo(
    () => [
      contentStage({
        name: 'range queries',
        module: 'density-based-spatial-clustering/range-query-cost',
        fn: 'rangeQueryCostStudy',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<CostResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<CostResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const result = finished ?? last
  const end = COST_SIZES.length - 1

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            result
              ? [
                  {
                    name: 'linear scan: $n$',
                    x: result.sizes,
                    y: result.brute,
                    colour: t.fg,
                    width: 2,
                    dash: 'dashed',
                  },
                  {
                    name: 'KD tree',
                    x: result.sizes,
                    y: result.tree,
                    colour: t.tab0,
                    width: 2,
                    markers: true,
                  },
                  {
                    name: 'points returned',
                    x: result.sizes,
                    y: result.neighbours,
                    colour: t.tab1,
                    width: 2,
                    markers: true,
                  },
                ]
              : [],
          ),
        ],
        {
          figure: fig,
          x: { label: 'number of points $n$', scale: 'log', limits: X_LIMITS },
          y: { label: 'distance evaluations per range query', scale: 'log', limits: Y_LIMITS },
        },
      ),
    [result, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What a range query costs, with and without a spatial index"
      caption={`DBSCAN makes one $\\varepsilon$-range query per point. A linear scan computes the distance to all $n$ points (dashed ink). A KD tree with ${LEAF_SIZE} points per leaf (blue) computes distances only inside the leaves whose bounding boxes come within $\\varepsilon$ of the query; the orange curve is the number of points a query returns. $\\varepsilon$ is the median core distance at minPts, so about half of the points are core points at every $n$. The density is held fixed as $n$ grows: blobs of 100 points spread over a larger box, or a uniform cube of volume $n$. In two dimensions the tree's cost stays flat at about two leaves per query. In a 16-dimensional uniform cube the boxes no longer exclude anything and the tree computes nearly every distance; clustered data keep a low intrinsic dimension and still prune.`}
      controls={
        <>
          <Choice
            label="data"
            value={values.kind}
            options={COST_DATA_OPTIONS}
            onChange={(v) => set({ kind: v })}
            width="auto"
          />
          <Choice
            label="dimension $d$"
            value={values.d}
            options={COST_DIMS}
            onChange={(v) => set({ d: v })}
            width="auto"
          />
          <NumberField
            label="minPts"
            value={values.minPts}
            onChange={(v) => set({ minPts: v })}
            min={2}
            max={40}
            integer
            ladder={[3, 5, 10, 20]}
          />
        </>
      }
      readouts={[
        { label: 'n', value: String(COST_SIZES[end]) },
        { label: 'ε (median core distance)', value: result ? result.eps[end].toFixed(3) : '…' },
        { label: 'linear scan, per query', value: String(COST_SIZES[end]) },
        { label: 'KD tree, per query', value: result ? result.tree[end].toFixed(1) : '…' },
        { label: 'points returned, per query', value: result ? result.neighbours[end].toFixed(1) : '…' },
        {
          label: 'saving',
          value: result ? `${(COST_SIZES[end] / result.tree[end]).toFixed(1)}×` : '…',
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}
