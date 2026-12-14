import { useCallback, useEffect, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, contours, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import {
  argmax,
  classProbabilities,
  EPISODE_CENTRE,
  episodeAccuracy,
  type Metric,
  prototypes,
  sampleEpisode,
  WORKED_QUERY,
  WORKED_SUPPORT,
} from '../_shared/prototypes'

type Episode = 'worked' | 'sampled'
const QUERIES = 10
const N = 61
const LIMITS: Record<Episode, [number, number]> = {
  worked: [-2.2, 2.2],
  sampled: [EPISODE_CENTRE[0] - 2.5, EPISODE_CENTRE[0] + 2.5],
}
const METRICS: { value: Metric; label: string }[] = [
  { value: 'sqeuclidean', label: 'squared Euclidean distance' },
  { value: 'cosine', label: 'cosine similarity (×10)' },
]
const EPISODES: { value: Episode; label: string }[] = [
  { value: 'worked', label: 'worked example (2-shot)' },
  { value: 'sampled', label: 'sampled episode' },
]

/**
 * One 3-way episode in a two-dimensional embedding: class prototypes (means of the support embeddings), the softmax over
 * negative distances that assigns a query, and the decision regions it induces (prototypes.ts, on engine calls).
 */
export function PrototypeEpisode() {
  const t = useTokens()
  const { values, set } = useParams({
    episode: 'worked' as Episode,
    metric: 'sqeuclidean' as Metric,
    shots: 1,
    draw: 1,
  })
  const { episode, metric, shots, draw } = values
  const colours = [t.tab0, t.tab1, t.tab2]

  const sampled = useMemo(() => sampleEpisode(draw, shots, QUERIES), [draw, shots])
  const initial = useMemo(
    () =>
      episode === 'worked'
        ? { support: WORKED_SUPPORT, query: WORKED_QUERY, queries: [] as number[][][] }
        : { support: sampled.support, query: EPISODE_CENTRE, queries: sampled.queries },
    [episode, sampled],
  )
  const [support, setSupport] = useState<number[][][]>(initial.support)
  const [query, setQuery] = useState<[number, number]>(initial.query)
  useEffect(() => {
    setSupport(initial.support)
    setQuery(initial.query)
  }, [initial])

  const [lo, hi] = LIMITS[episode]
  const G = useMemo(() => toFlat(linspace(lo, hi, N)), [lo, hi])
  const protos = useMemo(() => prototypes(support), [support])
  const field = useMemo(() => {
    const grid = G.flatMap((y) => G.map((x) => [x, y]))
    const probs = classProbabilities(grid, protos, metric)
    const rows = (f: (p: number[]) => number) => G.map((_, r) => probs.slice(r * N, (r + 1) * N).map(f))
    return {
      confidence: rows((p) => Math.max(...p)),
      // Class k's margin over the best other class; its zero contour is k's region boundary.
      margins: [0, 1, 2].map((k) => rows((p) => (p[k] ?? 0) - Math.max(...p.filter((_, j) => j !== k)))),
    }
  }, [G, protos, metric])
  const queryProbs = useMemo(() => classProbabilities([query], protos, metric)[0] ?? [], [query, protos, metric])
  const accuracy = useMemo(
    () => (initial.queries.length > 0 ? episodeAccuracy(initial.queries, protos, metric) : undefined),
    [initial, protos, metric],
  )
  const wrong = useMemo(
    () =>
      initial.queries.flatMap((qs, c) =>
        classProbabilities(qs, protos, metric)
          .map((p, i) => ({ p, q: qs[i] ?? [0, 0] }))
          .filter(({ p }) => argmax(p) !== c)
          .map(({ q }) => q),
      ),
    [initial, protos, metric],
  )

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(field.confidence, {
            x: G,
            y: G,
            ramp: palette.sequential,
            range: [1 / 3, 1],
            label: 'largest class probability',
            opacity: 0.45,
          }),
          ...field.margins.map((m) => contours(m, { x: G, y: G, levels: [0], colour: t.fg, labels: false })),
          lines(
            protos.map((c, k) => ({
              name: `distance to prototype ${k + 1}`,
              x: [query[0], c[0] ?? 0],
              y: [query[1], c[1] ?? 0],
              colour: colours[k],
              width: 1,
              dash: 'dashed' as const,
            })),
          ),
          ...initial.queries.map((qs, k) =>
            points([
              {
                name: `class ${k + 1} queries`,
                x: qs.map((q) => q[0] ?? 0),
                y: qs.map((q) => q[1] ?? 0),
                colour: colours[k],
                size: 4,
                opacity: 0.6,
              },
            ]),
          ),
          ...(wrong.length > 0
            ? [
                points([
                  {
                    name: 'misassigned queries',
                    x: wrong.map((q) => q[0] ?? 0),
                    y: wrong.map((q) => q[1] ?? 0),
                    colour: t.fg,
                    symbol: 'cross',
                    size: 9,
                  },
                ]),
              ]
            : []),
          points(
            support.map((s, k) => ({
              name: `class ${k + 1} support`,
              x: s.map((p) => p[0] ?? 0),
              y: s.map((p) => p[1] ?? 0),
              colour: colours[k],
              size: 9,
            })),
          ),
          points([
            {
              name: 'prototypes',
              x: protos.map((c) => c[0] ?? 0),
              y: protos.map((c) => c[1] ?? 0),
              colour: t.fg,
              symbol: 'diamond',
              size: 13,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'embedding z₁', limits: [lo, hi] },
          y: { label: 'embedding z₂', limits: [lo, hi] },
        },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [field, protos, support, query, initial, wrong, G, lo, hi, t],
  )

  const handles = [query, ...support.flat()] as [number, number][]
  const classOf = (i: number) => {
    let left = i - 1
    for (let k = 0; k < support.length; k++) {
      if (left < (support[k]?.length ?? 0)) return k
      left -= support[k]?.length ?? 0
    }
    return 0
  }
  const pad = 0.1 * (hi - lo)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Prototypes and query assignment in a 3-way episode"
      caption="Each class's prototype (ink diamond) is the mean of its support embeddings (large dots: class 1 blue, class 2 orange, class 3 green). Dashed lines in the class colours join the query to each prototype. A query goes to the class whose prototype is nearest: the shading is the largest softmax probability over the negative distances, and the ink lines are the region boundaries. With squared Euclidean distance the boundaries are straight lines, the perpendicular bisectors of the prototypes, because the classifier is linear in the embedding. With cosine similarity they are rays from the origin, so classes that differ in length but not in direction are confused. Drag the query (the amber handle) or any support point; a sampled episode also scores 10 queries per class (small dots, crosses mark the misassigned)."
      controls={
        <>
          <Select label="episode" value={episode} options={EPISODES} onChange={(v) => set({ episode: v as Episode })} />
          <Select label="comparison" value={metric} options={METRICS} onChange={(v) => set({ metric: v as Metric })} />
          <NumberField
            label="shots $K$ (sampled)"
            value={shots}
            onChange={(v) => set({ shots: v })}
            min={1}
            max={10}
            step={1}
            integer
          />
          <NumberField
            label="episode draw"
            value={draw}
            onChange={(v) => set({ draw: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        ...[0, 1, 2].map((k) => ({
          label: `p(class ${k + 1} | query)`,
          value: formatNumber(queryProbs[k] ?? NaN),
        })),
        {
          label: `accuracy on ${3 * QUERIES} queries`,
          value: accuracy === undefined ? '—' : `${formatNumber(100 * accuracy)}%`,
        },
      ]}
    >
      <ResponsiveChart
        square
        build={build}
        overlay={
          <DraggablePoints
            points={handles}
            constrain={inBox([lo + pad, hi - pad], [lo + pad, hi - pad])}
            colour={(i) => (i === 0 ? t.tab3 : (colours[classOf(i)] ?? t.fg))}
            labels={['query', ...handles.slice(1).map((_, i) => `support point ${i + 1}, class ${classOf(i + 1) + 1}`)]}
            onChange={(pts) => {
              const [q, ...rest] = pts
              if (q) setQuery([q[0], q[1]])
              let at = 0
              setSupport(
                support.map((s) =>
                  s.map(() => {
                    const p = rest[at++]
                    return p ? [p[0], p[1]] : [0, 0]
                  }),
                ),
              )
            }}
          />
        }
      />
    </FigureFrame>
  )
}
