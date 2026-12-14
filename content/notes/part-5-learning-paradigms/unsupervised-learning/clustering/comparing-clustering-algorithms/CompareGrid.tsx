import { useCallback, useMemo, useState } from 'react'
import { cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Select } from 'omai-render/react'
import type { Tokens } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { clusterSeries } from '../../_shared/groups'
import {
  DATASETS,
  METHODS,
  type CompareInput,
  type CompareResult,
  type DatasetId,
  type MethodId,
} from './compare.stage'

const DATA_OPTIONS = DATASETS.map((d) => ({ value: d.id, label: d.label }))

/** One panel: the points coloured by a labelling, titled. */
function panel(fig: Figure, t: Tokens, x: number[][], labels: number[], title: string, limit: number) {
  const sets = clusterSeries(t, x as [number, number][], labels)
  return cartesian(sets.length ? [points(sets.map((s) => ({ ...s, size: 4 })))] : [], {
    figure: fig,
    title,
    legend: false,
    aspect: 'equal',
    x: { limits: [-limit, limit], show: false },
    y: { limits: [-limit, limit], show: false },
  })
}

function Panel(props: { t: Tokens; x: number[][]; labels: number[]; title: string; limit: number }) {
  const { t, x, labels, title, limit } = props
  const build = useCallback((fig: Figure) => panel(fig, t, x, labels, title, limit), [t, x, labels, title, limit])
  return <ResponsiveChart className="min-w-0" square build={build} />
}

/** Eight omai clustering methods on five datasets: the clusterings of one dataset and the adjusted Rand index table. */
export function CompareGrid() {
  const t = useTokens()
  const { values, set } = useParams({ data: 'moons' as DatasetId, n: 400 })
  const { data, n } = values
  const input: CompareInput = useMemo(() => ({ n }), [n])

  const stages = useMemo(
    () => [
      contentStage<undefined, CompareResult>({
        name: 'eight methods on five datasets',
        module: 'comparing-clustering-algorithms/compare',
        fn: 'compare',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<CompareResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<CompareResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const result = finished ?? last
  const shown = result?.[data]
  const limit = useMemo(() => (shown ? 1.05 * Math.max(...shown.x.flatMap((p) => p.map(Math.abs))) : 3), [shown])
  const best = shown
    ? METHODS.reduce((a, m) => (shown.runs[m.id].ari > shown.runs[a].ari ? m.id : a), METHODS[0].id as MethodId)
    : undefined

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Eight clustering methods on five datasets"
      caption={`Five two-dimensional datasets, standardised, with ${n} points each. The first panel colours the points by the cluster that generated them; the other eight colour them by each method's clusters, with the adjusted Rand index (ARI) against the generating clusters in the title (1 is perfect agreement, 0 is chance). Grey points are noise (DBSCAN, HDBSCAN), single-point clusters or clusters beyond the sixth. k-means, the Gaussian mixture, Ward and single linkage and spectral clustering are given the true number of clusters; DBSCAN uses eps 0.3 and 5 neighbours, HDBSCAN a minimum cluster size of 15, mean shift a flat kernel with the bandwidth from estimateBandwidth at quantile 0.2, and spectral clustering a 10-nearest-neighbour graph. The table gives the ARI of every method on every dataset. Change the dataset or the number of points.`}
      controls={
        <>
          <Select label="dataset" value={data} options={DATA_OPTIONS} onChange={(v) => set({ data: v as DatasetId })} />
          <NumberField
            label="points $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={100}
            max={800}
            integer
            ladder={[200, 400, 600]}
          />
        </>
      }
      readouts={[
        { label: 'status', value: job.phase === 'running' ? 'computing…' : 'done' },
        {
          label: 'highest ARI here',
          value:
            shown && best ? `${METHODS.find((m) => m.id === best)?.label} (${shown.runs[best].ari.toFixed(2)})` : '…',
        },
      ]}
    >
      <div className={job.phase === 'running' ? 'opacity-60 transition-opacity' : 'transition-opacity'}>
        {shown ? (
          <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
            <Panel t={t} x={shown.x} labels={shown.y} title="generating clusters" limit={limit} />
            {METHODS.map((m) => {
              const r = shown.runs[m.id]
              return (
                <Panel
                  key={m.id}
                  t={t}
                  x={shown.x}
                  labels={r.labels}
                  title={`${m.label}: ARI ${r.ari.toFixed(2)}`}
                  limit={limit}
                />
              )
            })}
          </div>
        ) : (
          <p className="p-4 text-sm text-muted-foreground">Running the methods…</p>
        )}
        {result && (
          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-right text-xs tabular-nums">
              <thead>
                <tr className="text-muted-foreground">
                  <th className="p-1 text-left font-medium">ARI</th>
                  {METHODS.map((m) => (
                    <th key={m.id} className="p-1 font-medium">
                      {m.label}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {DATASETS.map((d) => (
                  <tr key={d.id} className={d.id === data ? 'bg-muted font-medium' : undefined}>
                    <td className="p-1 text-left">{d.label}</td>
                    {METHODS.map((m) => (
                      <td key={m.id} className="p-1">
                        {result[d.id].runs[m.id].ari.toFixed(2)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </FigureFrame>
  )
}
