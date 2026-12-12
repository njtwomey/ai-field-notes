import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Backdrop,
  DraggablePoints,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  useOverlay,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Button } from '@/components/ui/button'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import {
  type ConstraintPair,
  constrainedKMeansTrace,
  constraintClosure,
  relevantComponentMetric,
} from '../_shared/constrained-clustering'

const PER_BAR = 60
const LENGTH_SD = 2.5
const WIDTH_SD = 0.25
const GAP = 1.6
const MAX_STEPS = 60
const X_RANGE: [number, number] = [-8, 8]
const Y_RANGE: [number, number] = [-2.5, 4]

type Method = 'kmeans' | 'cop' | 'pck' | 'rca'
const METHODS: { value: Method; label: string }[] = [
  { value: 'kmeans', label: 'k-means (constraints ignored)' },
  { value: 'cop', label: 'COP-k-means (hard constraints)' },
  { value: 'pck', label: 'PCK-means (penalised constraints)' },
  { value: 'rca', label: 'learned metric (RCA), then k-means' },
]
type Click = 'must' | 'cannot'
const CLICKS: { value: Click; label: string }[] = [
  { value: 'must', label: 'must-link' },
  { value: 'cannot', label: 'cannot-link' },
]

/** Two long parallel bars: the classes. k-means with k = 2 prefers to cut them across. */
function bars(seed: number) {
  const zx = toFlat(new Generator(keyFromPath(0, seed, 'along')).normal([2 * PER_BAR]))
  const zy = toFlat(new Generator(keyFromPath(0, seed, 'across')).normal([2 * PER_BAR]))
  const x = zx.map((v, i) => [LENGTH_SD * v, (i < PER_BAR ? 0 : GAP) + WIDTH_SD * zy[i]])
  const y = x.map((_, i) => (i < PER_BAR ? 0 : 1))
  return { x, y }
}

/** `count` random pairs, each a must-link when its two points share a bar and a cannot-link otherwise. */
function randomConstraints(seed: number, y: number[], count: number) {
  const u = toFlat(new Generator(keyFromPath(0, seed, 'pairs')).uniform([Math.max(1, 2 * count)]))
  const mustLink: ConstraintPair[] = []
  const cannotLink: ConstraintPair[] = []
  for (let c = 0; c < count; c++) {
    const a = Math.floor(u[2 * c] * y.length)
    const b = Math.floor(u[2 * c + 1] * y.length)
    if (a === b) continue
    ;(y[a] === y[b] ? mustLink : cannotLink).push([a, b])
  }
  return { mustLink, cannotLink }
}

/** A click on the chart, in data coordinates (presses on a handle go to the handle). */
function ClickPoint({ onClick }: { onClick: (p: [number, number]) => void }) {
  const { dataOf } = useOverlay()
  return (
    <Backdrop
      cursor="pointer"
      onPointerDown={(e) => {
        const [x, y] = dataOf(e)
        onClick([x, y])
      }}
    />
  )
}

/**
 * Must-link and cannot-link constraints on two long bars: plain k-means, COP-k-means, PCK-means, and k-means in the
 * metric that relevant component analysis learns from the must-links.
 */
export function ConstrainedClustering() {
  const t = useTokens()
  const { values, set } = useParams({
    method: 'cop' as Method,
    constraints: 30,
    weight: 2,
    click: 'must' as Click,
    seed: 1,
  })
  const { method, constraints, weight, click, seed } = values
  const data = useMemo(() => bars(seed), [seed])
  const random = useMemo(() => randomConstraints(seed, data.y, constraints), [seed, data, constraints])
  const [added, setAdded] = useState<{ seed: number; mustLink: ConstraintPair[]; cannotLink: ConstraintPair[] }>({
    seed,
    mustLink: [],
    cannotLink: [],
  })
  const extra = added.seed === seed ? added : { seed, mustLink: [], cannotLink: [] }
  const [pending, setPending] = useState<number | null>(null)
  const [starts, setStarts] = useState<[number, number][]>([
    [-2, 0.8],
    [2, 0.8],
  ])
  const mustLink = useMemo(() => [...random.mustLink, ...extra.mustLink], [random, extra])
  const cannotLink = useMemo(() => [...random.cannotLink, ...extra.cannotLink], [random, extra])

  const states = useMemo(() => {
    const groups = constraintClosure(data.x.length, mustLink, cannotLink).members
    const metric = method === 'rca' ? relevantComponentMetric(data.x, groups) : null
    const space = metric ? metric.transformed : data.x
    const map = (p: readonly number[]) => (metric ? metric.whitening.map((w) => w[0] * p[0] + w[1] * p[1]) : [...p])
    const constrained = method === 'cop' || method === 'pck'
    const trace = constrainedKMeansTrace(
      space,
      starts.map(map),
      {
        rule: method === 'cop' ? 'cop' : 'pck',
        weight: method === 'pck' ? weight : 0,
        mustLink: constrained ? mustLink : [],
        cannotLink: constrained ? cannotLink : [],
      },
      MAX_STEPS,
    )
    // Every method is scored on the original constraints, in the original space.
    const broken = (labels: Int32Array) =>
      mustLink.filter(([a, b]) => labels[a] >= 0 && labels[b] >= 0 && labels[a] !== labels[b]).length +
      cannotLink.filter(([a, b]) => labels[a] >= 0 && labels[a] === labels[b]).length
    return trace.map((s) => {
      const centres = [0, 1].map((h) => {
        const rows = data.x.filter((_, i) => s.labels[i] === h)
        return rows.length > 0
          ? [rows.reduce((a, r) => a + r[0], 0) / rows.length, rows.reduce((a, r) => a + r[1], 0) / rows.length]
          : null
      })
      let agree = 0
      let disagree = 0
      s.labels.forEach((l, i) => {
        if (l === data.y[i]) agree++
        else if (l >= 0) disagree++
      })
      return {
        t: s.t,
        labels: s.labels,
        centres,
        failed: s.failed,
        broken: broken(s.labels),
        accuracy: Math.max(agree, disagree) / s.labels.length,
        unplaced: s.labels.filter((l) => l < 0).length,
      }
    })
  }, [data, method, mustLink, cannotLink, weight, starts])

  // The walk-through opens at iteration 0 and goes back there when the run changes.
  const settings = `${method}/${constraints}/${weight}/${seed}/${mustLink.length}/${cannotLink.length}/${starts.flat().join(',')}`
  const pb = usePlayback(states.length, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [settings, pause, seek])
  const s = states[Math.min(pb.frame, states.length - 1)]

  const onPlotClick = ([px, py]: [number, number]) => {
    let best = -1
    let bestD = Infinity
    data.x.forEach(([a, b], i) => {
      const dd = (a - px) ** 2 + (b - py) ** 2
      if (dd < bestD) {
        bestD = dd
        best = i
      }
    })
    if (best < 0 || bestD > 0.25) return
    if (pending === null || pending === best) {
      setPending(best)
      return
    }
    const pair: ConstraintPair = [pending, best]
    setAdded({
      seed,
      mustLink: click === 'must' ? [...extra.mustLink, pair] : extra.mustLink,
      cannotLink: click === 'cannot' ? [...extra.cannotLink, pair] : extra.cannotLink,
    })
    setPending(null)
  }

  const build = useCallback(
    (fig: Figure) => {
      const px = (i: number) => data.x[i][0]
      const py = (i: number) => data.x[i][1]
      const at = (rows: readonly number[]) => ({ x: rows.map(px), y: rows.map(py) })
      const seg = (pairs: readonly ConstraintPair[]) => ({
        x: pairs.flatMap(([a, b]) => [px(a), px(b), Number.NaN]),
        y: pairs.flatMap(([a, b]) => [py(a), py(b), Number.NaN]),
      })
      const ids = data.x.map((_, i) => i)
      const unplaced = ids.filter((i) => s.labels[i] < 0)
      const centres = s.centres.filter((c): c is number[] => c !== null)
      const sets: PointSet[] = [
        ...[0, 1].flatMap((h) => {
          const rows = ids.filter((i) => s.labels[i] === h)
          return rows.length > 0
            ? [{ name: `cluster ${h + 1}`, ...at(rows), colour: h === 1 ? t.tab1 : t.tab0, size: 5 }]
            : []
        }),
        ...(unplaced.length > 0 ? [{ name: 'unplaced', ...at(unplaced), colour: t.tab7, size: 8 }] : []),
      ]
      const marks: PointSet[] = [
        ...(pending !== null
          ? [{ name: 'first point of a new constraint', ...at([pending]), colour: t.fg, symbol: 'diamond', size: 12 }]
          : []),
        ...(centres.length > 0
          ? [
              {
                name: 'cluster means',
                x: centres.map((c) => c[0]),
                y: centres.map((c) => c[1]),
                colour: t.fg,
                symbol: 'diamond',
                size: 11,
              },
            ]
          : []),
      ]
      return cartesian(
        [
          points(sets),
          lines([
            ...(mustLink.length > 0 ? [{ name: 'must-link', ...seg(mustLink), colour: t.tab2, width: 1.5 }] : []),
            ...(cannotLink.length > 0
              ? [{ name: 'cannot-link', ...seg(cannotLink), colour: t.tab7, width: 1.5, dash: 'dashed' as const }]
              : []),
          ]),
          ...(marks.length > 0 ? [points(marks)] : []),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁', limits: X_RANGE }, y: { label: 'x₂', limits: Y_RANGE } },
      )
    },
    [data, s, pending, mustLink, cannotLink, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Constraints move the constrained points; a learned metric moves them all"
      caption="Two long parallel bars of 60 points each are the two classes. Plain k-means with k = 2 cuts them across the middle, because that split has the lower inertia. Random pairs become must-links (green, same bar) or cannot-links (red dashed, different bars); click two points to add a constraint of the chosen kind. COP-k-means places each point, in index order, in the nearest cluster that breaks no constraint with the points already placed, and fails when a point has no legal cluster (red points are unplaced). PCK-means pays w per broken constraint instead. RCA learns a Mahalanobis metric from the must-link groups and runs plain k-means in it, so the constraints reshape the distance for every point. Drag the two starting centroids (ink) and step through the iterations with the player. With 30 constraints COP-k-means and PCK-means change little or fail; with 200, PCK-means finds the bars; the learned metric finds them with a handful of must-links."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <Select label="method" value={method} options={METHODS} onChange={(v) => set({ method: v })} />
            <NumberField
              label="random constraints"
              value={constraints}
              onChange={(v) => set({ constraints: v })}
              min={0}
              max={400}
              integer
              ladder={[0, 10, 30, 100, 200]}
              slider={false}
            />
            <NumberField
              label="PCK-means cost per broken constraint w"
              value={weight}
              onChange={(v) => set({ weight: v })}
              min={0.01}
              max={100}
              ladder={[0.5, 2, 10]}
              slider={false}
            />
            <Select label="two clicks add a" value={click} options={CLICKS} onChange={(v) => set({ click: v })} />
            <NumberField
              label="data seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={1}
              max={999}
              integer
              slider={false}
            />
            <Button
              variant="outline"
              size="sm"
              disabled={extra.mustLink.length + extra.cannotLink.length === 0}
              onClick={() => {
                setAdded({ seed, mustLink: [], cannotLink: [] })
                setPending(null)
              }}
            >
              Clear clicked constraints
            </Button>
          </div>
          <Player controller={pb} stamp={(f) => `iteration ${states[Math.min(f, states.length - 1)].t}`} />
        </div>
      }
      readouts={[
        { label: 'iteration', value: String(s.t) },
        { label: 'accuracy against the bars', value: formatNumber(s.accuracy) },
        { label: 'constraints broken', value: `${s.broken} of ${mustLink.length + cannotLink.length}` },
        { label: 'unplaced points', value: s.failed ? `${s.unplaced} (COP-k-means failed)` : String(s.unplaced) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 320}
        narrowAspect={1.4}
        build={build}
        overlay={
          <>
            <ClickPoint onClick={onPlotClick} />
            <DraggablePoints
              points={starts}
              colour={t.fg}
              labels={['start 1', 'start 2']}
              onChange={(pts) => setStarts(pts.map((p): [number, number] => [p[0], p[1]]))}
            />
          </>
        }
      />
    </FigureFrame>
  )
}
