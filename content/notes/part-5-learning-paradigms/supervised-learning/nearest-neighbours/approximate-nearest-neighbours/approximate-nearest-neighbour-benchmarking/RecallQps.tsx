import { useCallback } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

/**
 * Measured with faiss-cpu 1.15.1 on one thread of an Apple M1 Pro: 10^5 vectors and 1000 queries in 64 dimensions from
 * a mixture of 256 Gaussian clusters (the data of the FAISS note), best of three timings. Each row: 10-recall@10, 1-recall@1, queries per
 * second, and the search parameter.
 */
const RUNS: { name: string; knob: string; rows: [number, number, number, number][] }[] = [
  {
    name: 'IVF1024,Flat',
    knob: 'nprobe',
    rows: [
      [0.621, 0.681, 136590, 1],
      [0.851, 0.891, 111458, 2],
      [0.977, 0.99, 88625, 4],
      [1.0, 1.0, 66083, 8],
      [1.0, 1.0, 40899, 16],
      [1.0, 1.0, 24736, 32],
      [1.0, 1.0, 13434, 64],
    ],
  },
  {
    name: 'HNSW32',
    knob: 'efSearch',
    rows: [
      [0.937, 0.945, 66646, 10],
      [0.958, 0.96, 45581, 16],
      [0.971, 0.971, 28462, 32],
      [0.983, 0.983, 18296, 64],
      [0.991, 0.991, 11739, 128],
      [0.995, 0.995, 6263, 256],
    ],
  },
  {
    name: 'IVF1024,PQ16,RFlat',
    knob: 'nprobe',
    rows: [
      [0.62, 0.681, 50247, 1],
      [0.85, 0.891, 43331, 2],
      [0.976, 0.99, 39187, 4],
      [0.998, 1.0, 33029, 8],
      [0.999, 1.0, 24691, 16],
      [0.999, 1.0, 16750, 32],
    ],
  },
  {
    name: 'IVF1024,PQ16',
    knob: 'nprobe',
    rows: [
      [0.555, 0.479, 58848, 1],
      [0.698, 0.581, 50648, 2],
      [0.759, 0.629, 44811, 4],
      [0.767, 0.631, 37025, 8],
      [0.767, 0.631, 26862, 16],
      [0.767, 0.631, 18593, 32],
      [0.767, 0.631, 10959, 64],
    ],
  },
]
const FLAT_QPS = 1828
const METRICS = [
  { value: 'r10', label: '10-recall@10' },
  { value: 'r1', label: '1-recall@1' },
] as const
type Metric = (typeof METRICS)[number]['value']
const X_RANGE: [number, number] = [0.45, 1.005]
const Y_RANGE: [number, number] = [1000, 200000]

/** Recall against throughput for four FAISS indexes, with a draggable recall target. */
export function RecallQps() {
  const t = useTokens()
  const { values, set } = useParams({ metric: 'r10' as Metric, target: 0.95 })
  const col = values.metric === 'r10' ? 0 : 1

  const build = useCallback(
    (fig: Figure) => {
      const colours = [t.tab0, t.tab1, t.tab2, t.tab3]
      return cartesian(
        [
          lines(
            RUNS.map((r, i) => ({
              name: r.name,
              x: r.rows.map((row) => row[col]),
              y: r.rows.map((row) => row[2]),
              colour: colours[i],
              width: 2,
            })),
          ),
          points([{ name: 'exact (Flat)', x: [1], y: [FLAT_QPS], colour: t.fg, symbol: 'diamond', size: 14 }]),
        ],
        {
          figure: fig,
          x: { label: values.metric === 'r10' ? '10-recall@10' : '1-recall@1', limits: X_RANGE },
          y: { label: 'queries per second', scale: 'log', limits: Y_RANGE },
        },
      )
    },
    [col, values.metric, t],
  )
  const best = RUNS.map((r) => {
    const ok = r.rows.filter((row) => row[col] >= values.target)
    if (!ok.length) return { name: r.name, text: 'never reaches it' }
    const top = ok.reduce((a, b) => (b[2] > a[2] ? b : a))
    return { name: r.name, text: `${formatNumber(top[2])} QPS (${r.knob} ${top[3]})` }
  })

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Recall against queries per second"
      caption="Each curve sweeps one search-time parameter of one index; up and to the right is better, and the upper-right envelope is the Pareto frontier. Measured with FAISS on 100 000 synthetic vectors of dimension 64, one thread. Drag the recall target to read off the fastest setting of each index that reaches it. Plain IVF-PQ saturates below 0.77: its 16-byte codes cannot resolve the nearest neighbours however many lists it scans, and re-ranking with the exact vectors (RFlat) removes that ceiling."
      controls={
        <>
          <Select label="recall measure" value={values.metric} options={METRICS} onChange={(v) => set({ metric: v })} />
          <NumberField
            label="recall target"
            value={values.target}
            onChange={(v) => set({ target: v })}
            min={0.5}
            max={1}
            step={0.005}
          />
        </>
      }
      readouts={[
        ...best.map((b) => ({ label: b.name, value: b.text })),
        { label: 'exact scan', value: `${FLAT_QPS} QPS` },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 380}
        narrowAspect={1.2}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab4}
            axis="x"
            value={values.target}
            onChange={(v) => set({ target: v })}
            min={0.5}
            max={1}
            step={0.005}
            label="recall target"
          />
        }
      />
    </FigureFrame>
  )
}
