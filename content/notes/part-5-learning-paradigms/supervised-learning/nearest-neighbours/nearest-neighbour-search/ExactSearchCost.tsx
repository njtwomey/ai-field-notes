import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { SearchCostInput, SearchCostResult } from '../_shared/neighbours'

type Data = SearchCostInput['data']

const DIMS = [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 32]
const QUERIES = 50
const DATA = [
  { value: 'cube', label: 'uniform in the cube' },
  { value: 'plane', label: 'on a 2-D plane in the cube' },
] as const

/** The share of stored points an exact k-d or ball tree query measures, against the dimension, beside a scan. */
export function ExactSearchCost() {
  const t = useTokens()
  const { values, set } = useParams({ n: 2000, k: 5, data: 'cube' as Data, seed: 1 })
  const input = useMemo(
    (): SearchCostInput => ({
      n: values.n,
      k: values.k,
      dims: DIMS,
      queries: QUERIES,
      data: values.data,
      seed: values.seed,
    }),
    [values.n, values.k, values.data, values.seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, SearchCostResult>({
        name: 'querying the trees',
        module: 'nearest-neighbour-search/search-cost',
        fn: 'cost',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<SearchCostResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<SearchCostResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const r = finished ?? last
  const at = (d: number, xs: number[] | undefined) => (r && xs ? formatNumber(xs[r.dims.indexOf(d)]) : '…')

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'brute-force scan',
              x: [DIMS[0], DIMS[DIMS.length - 1]],
              y: [1, 1],
              colour: t.muted,
              dash: 'dashed',
            },
            { name: 'k-d tree', x: r?.dims ?? [], y: r?.kd ?? [], colour: t.tab0, markers: true },
            { name: 'ball tree', x: r?.dims ?? [], y: r?.ball ?? [], colour: t.tab1, markers: true },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'dimension $d$', limits: [DIMS[0], DIMS[DIMS.length - 1]] },
          y: { label: 'share of points measured', scale: 'log', limits: [0.001, 1.5] },
        },
      ),
    [r, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Exact search: how much of the data a tree query measures"
      caption="Each curve is the mean share of the $n$ stored points whose distance an exact $k$-nearest-neighbour query computes, over 50 queries drawn like the data, for omai-engine's k-d tree (blue) and ball tree (orange), with leaves of 10 points; a brute-force scan measures every point (dashed grey). Uniform data in the unit cube: the trees measure 1 to 2% of the points in 2 dimensions and almost all of them by 16 to 20, where a scan is as good and simpler. Data on a 2-D plane inside the cube: the trees keep pruning in every dimension, because what matters is the intrinsic dimension of the data, not the number of coordinates."
      controls={
        <>
          <NumberField
            label="stored points $n$"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={200}
            max={8000}
            step={100}
            integer
            ladder={[500, 2000, 8000]}
          />
          <NumberField
            label="neighbours $k$"
            value={values.k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={50}
            step={1}
            integer
            ladder={[1, 5, 20]}
          />
          <Select label="data" value={values.data} options={DATA} onChange={(v) => set({ data: v })} />
          <NumberField
            label="data seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={50}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'k-d tree, d = 2', value: at(2, r?.kd) },
        { label: 'k-d tree, d = 16', value: at(16, r?.kd) },
        { label: 'ball tree, d = 16', value: at(16, r?.ball) },
      ]}
    >
      <ResponsiveChart aspect={720 / 320} build={build} />
    </FigureFrame>
  )
}
