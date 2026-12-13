import { useCallback, useMemo, useState } from 'react'
import { cartesian, points, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import type { Tokens } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { rampPoints } from '../_shared/colour'
import { CLUSTER_SD, mapSample, type MapDataId, type MethodId } from '../_shared/embeddings'
import { QUALITY_KS, type MapInput, type MapResult, type MethodRun } from './method-map.stage'

const DATASETS = [
  { value: 'roll', label: 'Swiss roll' },
  { value: 'clusters', label: 'three clusters in 10-D' },
] as const

/** The methods, what each keeps, and the job that runs them (fast spectral methods, the two SGD layouts, t-SNE). */
const METHODS: { id: MethodId; label: string; keeps: string; job: 0 | 1 | 2 }[] = [
  { id: 'pca', label: 'PCA', keeps: 'linear variance', job: 0 },
  { id: 'isomap', label: 'Isomap', keeps: 'geodesic distances', job: 0 },
  { id: 'lle', label: 'LLE', keeps: 'local linear weights', job: 0 },
  { id: 'eigenmaps', label: 'Laplacian eigenmaps', keeps: 'graph neighbours close', job: 0 },
  { id: 'umap', label: 'UMAP', keeps: 'fuzzy neighbour graph', job: 1 },
  { id: 'pacmap', label: 'PaCMAP', keeps: 'near and mid-near pairs', job: 1 },
  { id: 'tsne', label: 't-SNE', keeps: 'neighbour probabilities', job: 2 },
]
const JOB_METHODS = [0, 1, 2].map((j) => METHODS.filter((m) => m.job === j).map((m) => m.id))
const JOB_NAMES = ['PCA, Isomap, LLE, Laplacian eigenmaps', 'UMAP and PaCMAP', 't-SNE']

type Settings = Omit<MapInput, 'methods'>

/** The coloured points of one panel: bands along the roll, or one colour per cluster. */
function series(t: Tokens, y: readonly number[][], colour: readonly number[], labelled: boolean): PointSet[] {
  const xs = y.map((p) => p[0])
  const ys = y.map((p) => p[1])
  if (!labelled) return rampPoints(colour, xs, ys, 'position along the roll', { size: 3 })
  const slots = [t.tab0, t.tab1, t.tab2]
  return slots
    .map((c, g) => {
      const idx = colour.flatMap((v, i) => (v === g ? [i] : []))
      return {
        name: `cluster, sd ${CLUSTER_SD[g]}`,
        x: idx.map((i) => xs[i]),
        y: idx.map((i) => ys[i]),
        colour: c,
        size: 3,
      }
    })
    .filter((s) => s.x.length > 0)
}

/** Equal-aspect limits around the points, with a margin. */
function limits(y: readonly number[][]): { x: [number, number]; y: [number, number] } {
  if (y.length === 0) return { x: [-1, 1], y: [-1, 1] }
  const lo = [0, 1].map((d) => Math.min(...y.map((p) => p[d])))
  const hi = [0, 1].map((d) => Math.max(...y.map((p) => p[d])))
  const half = 0.55 * Math.max(hi[0] - lo[0], hi[1] - lo[1]) || 1
  const mid = [0, 1].map((d) => (lo[d] + hi[d]) / 2)
  return { x: [mid[0] - half, mid[0] + half], y: [mid[1] - half, mid[1] + half] }
}

function Panel(props: { y: number[][]; colour: number[]; labelled: boolean; title: string; note?: string }) {
  const { y, colour, labelled, title, note } = props
  const t = useTokens()
  const build = useCallback(
    (fig: Figure) => {
      const sets = series(t, y, colour, labelled)
      const lim = limits(y)
      return cartesian(sets.length ? [points(sets)] : [], {
        figure: fig,
        title,
        legend: false,
        aspect: 'equal',
        x: { limits: lim.x, show: false },
        y: { limits: lim.y, show: false },
      })
    },
    [t, y, colour, labelled, title],
  )
  if (note !== undefined)
    return (
      <div className="flex aspect-square min-w-0 flex-col items-center justify-center p-2 text-center text-xs text-muted-foreground">
        <span className="font-medium text-foreground">{title}</span>
        <span>{note}</span>
      </div>
    )
  return <ResponsiveChart className="min-w-0" square build={build} />
}

/** The last finished result of a job, kept on screen while the next one runs. */
function useLastResult(settings: Settings, job: 0 | 1 | 2) {
  const input: MapInput = useMemo(() => ({ ...settings, methods: JOB_METHODS[job] }), [settings, job])
  const stages = useMemo(
    () => [
      contentStage<undefined, MapResult>({
        name: JOB_NAMES[job],
        module: 'manifold-learning/method-map',
        fn: 'methodMap',
        input: () => input,
      }),
    ],
    [input, job],
  )
  const run = useJob<MapResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<MapResult | undefined>(undefined)
  const finished = run.phase === 'done' ? run.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  return { result: finished ?? last, running: run.phase === 'running', error: run.phase === 'error' }
}

const same = (a: Settings, b: Settings) =>
  a.data === b.data &&
  a.n === b.n &&
  a.k === b.k &&
  a.tsneIter === b.tsneIter &&
  a.umapEpochs === b.umapEpochs &&
  a.seed === b.seed

const fmt = (v: number | undefined) => (v === undefined || Number.isNaN(v) ? '–' : v.toFixed(3))

/** Seven engine embeddings of one sample beside its true geometry, each scored for local and global faithfulness. */
export function MethodMap() {
  const { values, set } = useParams({
    data: 'roll' as MapDataId,
    n: 400,
    k: 6,
    tsneIter: 500,
    umapEpochs: 200,
    seed: 1,
    K: 10 as number,
  })
  const { data, n, k, tsneIter, umapEpochs, seed, K } = values
  const settings: Settings = useMemo(
    () => ({ data, n, k, tsneIter, umapEpochs, seed }),
    [data, n, k, tsneIter, umapEpochs, seed],
  )
  const jobs = [useLastResult(settings, 0), useLastResult(settings, 1), useLastResult(settings, 2)]
  const sample = useMemo(() => mapSample(data, n, seed), [data, n, seed])
  const ki = QUALITY_KS.indexOf(K as (typeof QUALITY_KS)[number])

  const rows = METHODS.map((m) => {
    const res = jobs[m.job].result
    const run: MethodRun | undefined = res?.runs[m.id]
    const stale = res === undefined || !same(res.input, settings)
    return { ...m, res, run, stale }
  })
  const running = jobs.some((j) => j.running)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What each method keeps"
      caption={`One sample embedded in two dimensions by seven omai-engine methods, beside its true geometry (first panel). The Swiss roll (${n} points, noise 0.1) is an 89.4 by 21 rectangle rolled up in three dimensions; its points are coloured by position along the roll, and the true geometry is the unrolled rectangle. The clusters are three Gaussian blobs in ten dimensions with standard deviations 0.5, 1 and 2, the second and third centred 10 and 30 from the first; the first panel shows their true sizes and spacing in the plane of the centres. The table scores every embedding against the true geometry: trustworthiness $T(K)$ penalises false neighbours, continuity $C(K)$ penalises lost ones, $Q_{NX}(K)$ is the fraction of the $K$ nearest neighbours kept, and $\\rho$ is the Spearman correlation between true and embedded distances over all pairs, a global measure. Isomap, LLE, Laplacian eigenmaps, UMAP and PaCMAP use the $k$-nearest-neighbour graph; t-SNE uses perplexity 30. Raise $k$ on the Swiss roll from 6 to 8 and Isomap's graph short-circuits between layers of the roll. On the clusters the graph has one piece per cluster at every $k$ up to 30, so Isomap has no embedding. Change the seed to redraw the sample and see which pictures survive.${
        jobs.some((j) => j.error) ? ' (A method failed to run.)' : ''
      }`}
      controls={
        <>
          <Select label="data" value={data} options={DATASETS} onChange={(v) => set({ data: v as MapDataId })} />
          <NumberField
            label="points $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={100}
            max={800}
            integer
            ladder={[200, 400, 600]}
          />
          <NumberField
            label="neighbours $k$"
            value={k}
            onChange={(v) => set({ k: v })}
            min={3}
            max={30}
            integer
            ladder={[5, 6, 8, 10, 15]}
          />
          <NumberField
            label="t-SNE iterations"
            value={tsneIter}
            onChange={(v) => set({ tsneIter: v })}
            min={50}
            max={2000}
            integer
            ladder={[250, 500, 1000]}
          />
          <NumberField
            label="UMAP epochs"
            value={umapEpochs}
            onChange={(v) => set({ umapEpochs: v })}
            min={10}
            max={1000}
            integer
            ladder={[100, 200, 500]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={99}
            integer
            ladder={[1, 2, 3]}
          />
          <Choice label="scored at $K$" value={K} options={[...QUALITY_KS]} onChange={(v) => set({ K: v })} />
        </>
      }
      readouts={[{ label: 'status', value: running ? 'computing…' : 'done' }]}
    >
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        <Panel
          y={sample.view}
          colour={sample.colour}
          labelled={sample.labelled}
          title={data === 'roll' ? 'true: unrolled sheet' : 'true: plane of the centres'}
        />
        {rows.map((r) => (
          <div key={r.id} className={r.stale ? 'opacity-50 transition-opacity' : 'transition-opacity'}>
            {r.res && r.run ? (
              <Panel
                y={r.run.y}
                colour={r.res.colour}
                labelled={r.res.labelled}
                title={r.label}
                note={r.run.error === undefined ? undefined : 'neighbour graph disconnected: no geodesic distances'}
              />
            ) : (
              <Panel y={[]} colour={[]} labelled={false} title={r.label} note="computing…" />
            )}
          </div>
        ))}
      </div>
      <div className="mt-4 overflow-x-auto">
        <table className="w-full text-right text-xs tabular-nums">
          <thead>
            <tr className="text-muted-foreground">
              <th className="p-1 text-left font-medium">method</th>
              <th className="p-1 text-left font-medium">keeps</th>
              <th className="p-1 font-medium">T({K})</th>
              <th className="p-1 font-medium">C({K})</th>
              <th className="p-1 font-medium">
                Q<sub>NX</sub>({K})
              </th>
              <th className="p-1 font-medium">ρ (all pairs)</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => {
              const q = r.run?.quality[ki]
              return (
                <tr key={r.id} className={r.stale ? 'text-muted-foreground' : undefined}>
                  <td className="p-1 text-left">{r.label}</td>
                  <td className="p-1 text-left">{r.keeps}</td>
                  <td className="p-1">{fmt(q?.trustworthiness)}</td>
                  <td className="p-1">{fmt(q?.continuity)}</td>
                  <td className="p-1">{fmt(q?.kept)}</td>
                  <td className="p-1">{fmt(r.run?.rho)}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </FigureFrame>
  )
}
