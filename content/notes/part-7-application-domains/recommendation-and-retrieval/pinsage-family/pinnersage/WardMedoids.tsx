import { useCallback, useMemo } from 'react'
import { cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linkageMatrix } from 'omai-engine/cluster'
import { Generator } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
import { MathText } from '@/components/content/MathText'

type Point = { x: number; y: number; age: number }

/** A user's action pins in a 2-D stand-in for embedding space: three interests of different recency, plus strays. */
function actions(): Point[] {
  const r = new Generator(20)
  const blob = (cx: number, cy: number, sd: number, n: number, age0: number, age1: number) =>
    Array.from({ length: n }, () => ({
      x: cx + sd * item(r.normal([])),
      y: cy + sd * item(r.normal([])),
      age: Math.round(age0 + (age1 - age0) * item(r.uniform([]))),
    }))
  return [
    ...blob(-2.2, 1.2, 0.35, 9, 0, 15),
    ...blob(2.0, 1.8, 0.4, 8, 30, 85),
    ...blob(0.3, -1.8, 0.35, 6, 5, 60),
    { x: -0.5, y: 0.3, age: 3 },
    { x: 3.0, y: -1.2, age: 40 },
    { x: -2.8, y: -1.6, age: 70 },
  ]
}

const POINTS = actions()
const M = POINTS.length
const MAX_CLUSTERS = 8

type Merge = { a: number[]; b: number[]; d: number }

/**
 * Ward clustering (omai-engine's linkage matrix) as a merge history of member lists. Heights are squared, the Ward
 * criterion on squared Euclidean distances.
 */
function wardMerges(points: Point[]): Merge[] {
  const members = new Map<number, number[]>(points.map((_, i) => [i, [i]]))
  return linkageMatrix(
    points.map((p) => [p.x, p.y]),
    'ward',
  ).map(([left, right, height], k) => {
    const a = members.get(left) ?? []
    const b = members.get(right) ?? []
    members.set(points.length + k, [...a, ...b])
    return { a, b, d: height ** 2 }
  })
}

const MERGES = wardMerges(POINTS)

/** PinnerSage's cluster extraction: the largest merged clusters whose merge distance is at most alpha. */
function clustersAt(alpha: number): number[][] {
  const chosen: number[][] = []
  const used = new Set<number>()
  for (const m of [...MERGES].sort((p, q) => q.d - p.d)) {
    if (m.d > alpha) continue
    const union = [...m.a, ...m.b]
    if (union.some((i) => used.has(i))) continue
    union.forEach((i) => used.add(i))
    chosen.push(union.sort((p, q) => p - q))
  }
  return chosen.sort((p, q) => p[0] - q[0])
}

const HEIGHTS = MERGES.map((m) => m.d)
// The smallest threshold index that yields at most MAX_CLUSTERS clusters, so every cluster gets its own colour.
const FIRST = HEIGHTS.findIndex((h) => clustersAt(h).length <= MAX_CLUSTERS)
// Start at the first threshold with three clusters covering all but the three strays, one cluster per interest.
const START = HEIGHTS.findIndex((h) => clustersAt(h).length === 3 && clustersAt(h).flat().length >= M - 3)

const sq = (i: number, j: number) => (POINTS[i].x - POINTS[j].x) ** 2 + (POINTS[i].y - POINTS[j].y) ** 2

/** The member minimising the sum of squared distances to the other members. */
const medoidOf = (c: number[]) =>
  c.reduce((best, m) => (c.reduce((s, j) => s + sq(m, j), 0) < c.reduce((s, j) => s + sq(best, j), 0) ? m : best))

type Lambda = '0' | '0.01' | '0.1'

const LAMBDAS: { value: Lambda; label: string }[] = [
  { value: '0', label: '0' },
  { value: '0.01', label: '0.01' },
  { value: '0.1', label: '0.1' },
]
/** The merge index whose distance is closest to a typed threshold. */
const nearestStep = (alpha: number) =>
  HEIGHTS.reduce(
    (best, h, i) => (i >= FIRST && Math.abs(h - alpha) < Math.abs(HEIGHTS[best] - alpha) ? i : best),
    FIRST,
  )

/** Ward clustering of one user's action pins at a merge threshold, with medoids and time-decayed importance. */
export function WardMedoids() {
  const t = useTokens()
  const { values, set } = useParams({ step: START, lambda: '0.01' as Lambda })
  const alpha = HEIGHTS[values.step]
  const clusters = useMemo(() => clustersAt(alpha), [alpha])

  const { groups, strays, medoids, ranked } = useMemo(() => {
    const group = new Array<number>(M).fill(-1)
    clusters.forEach((c, g) => c.forEach((i) => (group[i] = g)))
    const out = POINTS.map((_, i) => i).filter((i) => group[i] < 0)
    const l = Number(values.lambda)
    const importance = clusters.map((c) => c.reduce((s, i) => s + Math.exp(-l * POINTS[i].age), 0))
    const order = clusters.map((c, g) => ({ g, n: c.length, w: importance[g] })).sort((a, b) => b.w - a.w)
    return { groups: clusters, strays: out, medoids: clusters.map(medoidOf), ranked: order }
  }, [clusters, values.lambda])

  const build = useCallback(
    (fig: Figure) => {
      const slots = [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7]
      const sets = [
        ...groups.map((c, g) => ({
          name: `cluster ${g + 1}`,
          x: c.map((i) => POINTS[i].x),
          y: c.map((i) => POINTS[i].y),
          colour: slots[g % slots.length],
          size: 8,
        })),
        ...(strays.length
          ? [
              {
                name: 'in no cluster',
                x: strays.map((i) => POINTS[i].x),
                y: strays.map((i) => POINTS[i].y),
                colour: t.muted,
                size: 8,
              },
            ]
          : []),
        ...(medoids.length
          ? [
              {
                name: 'medoid',
                x: medoids.map((i) => POINTS[i].x),
                y: medoids.map((i) => POINTS[i].y),
                colour: t.fg,
                symbol: 'diamond' as const,
                size: 13,
              },
            ]
          : []),
      ]
      return cartesian(sets.length ? [points(sets)] : [], {
        figure: fig,
        aspect: 'equal',
        x: { label: 'embedding dimension 1', limits: [-4, 4] },
        y: { label: 'embedding dimension 2', limits: [-3.5, 3.5] },
      })
    },
    [groups, strays, medoids, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Ward clusters, medoids and importance"
      controls={
        <>
          <NumberField
            label="merge threshold α (index into merge distances)"
            value={values.step}
            onChange={(v) => set({ step: Math.min(HEIGHTS.length - 1, Math.max(FIRST, Math.round(v))) })}
            min={FIRST}
            max={HEIGHTS.length - 1}
            step={1}
            integer
            format={(v) => formatNumber(HEIGHTS[v] ?? 0)}
            parse={(s) => {
              const typed = Number(s)
              return Number.isFinite(typed) ? nearestStep(typed) : null
            }}
          />
          <Choice
            label="decay λ per day"
            value={values.lambda}
            options={LAMBDAS}
            onChange={(v) => set({ lambda: v })}
          />
        </>
      }
      readouts={[
        { label: 'clusters', value: clusters.length },
        { label: 'pins in no cluster', value: strays.length },
        {
          label: 'importance, highest first',
          value: ranked
            .slice(0, 4)
            .map((r) => `cluster ${r.g + 1} (${r.n} pins): ${formatNumber(r.w)}`)
            .join('; '),
        },
      ]}
      caption={
        <MathText text="Points are one user's action pins in a two-dimensional stand-in for the embedding space: a recent interest on the left, an old one on the right, a mixed one below and three strays. Step the threshold $\alpha$ through the merge distances with the arrows. The clusters are the largest groups merged at distance at most $\alpha$; large ink points are their medoids. As in the published algorithm, a pin that merges only above $\alpha$ joins no cluster (grey). Importance sums $e^{-\lambda \cdot \mathrm{age}}$ over a cluster's pins, with age in days." />
      }
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.1} build={build} />
    </FigureFrame>
  )
}
