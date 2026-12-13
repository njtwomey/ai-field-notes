/**
 * Shattering and Rademacher complexity on a point set the reader moves (omai-engine/learn `conceptClasses`,
 * `empiricalRademacher` and `rademacherBoundFinite`): every labelling of the points, whether half-planes, rectangles
 * or intervals realise it, and the empirical Rademacher complexity of what they realise.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { conceptClasses, empiricalRademacher, rademacherBoundFinite, type ConceptClass } from 'omai-engine/learn'
import { keyFromPath } from 'omai-engine/random'
import { cartesian, lines, points as pointLayer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  type ReadoutItem,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { slot } from '@lab/kit/plot/data'

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—')
type Pt = [number, number]
const START: Pt[] = [
  [-0.6, -0.4],
  [0.7, -0.5],
  [0.1, 0.7],
  [0.6, 0.5],
  [-0.7, 0.4],
  [0, -0.9],
  [-0.2, 0.1],
  [0.9, 0.1],
]
const DRAWS = 1000

type Family = 'half-planes' | 'rectangles' | 'intervals'
const FAMILIES: { value: Family; label: string }[] = [
  { value: 'half-planes', label: 'half-planes (VC dimension 3)' },
  { value: 'rectangles', label: 'axis-aligned rectangles (VC 4)' },
  { value: 'intervals', label: 'intervals on x₁ (VC 2)' },
]
/** The class and how a point of the plane is given to it (intervals read x₁ only). */
const CLASSES: Record<Family, { cls: ConceptClass; coords: (p: Pt) => number[] }> = {
  'half-planes': { cls: conceptClasses.halfspaces(2), coords: (p) => [...p] },
  rectangles: { cls: conceptClasses.boxes(2), coords: (p) => [...p] },
  intervals: { cls: conceptClasses.interval, coords: (p) => [p[0]] },
}

/** Every labelling of the points (±1, point i is bit i of the labelling's index) and whether the class realises it. */
function shatteringTable(pts: readonly Pt[], family: Family) {
  const { cls, coords } = CLASSES[family]
  const xs = pts.map(coords)
  const labellings: number[][] = []
  const realised: boolean[] = []
  for (let mask = 0; mask < 2 ** pts.length; mask++) {
    const labels = pts.map((_, i) => (mask >> i) % 2 === 1)
    labellings.push(labels.map((l) => (l ? 1 : -1)))
    realised.push(cls.realises(xs, labels))
  }
  const count = realised.filter(Boolean).length
  return { labellings, realised, count, shattered: count === labellings.length }
}

/** `value` once it has stopped changing for `ms` milliseconds (a new length passes at once). */
function useSettled<T extends readonly unknown[]>(value: T, ms: number): T {
  const [held, setHeld] = useState(value)
  useEffect(() => {
    if (value.length !== held.length) {
      setHeld(value)
      return
    }
    const id = setTimeout(() => setHeld(value), ms)
    return () => clearTimeout(id)
  }, [value, held.length, ms])
  return value.length === held.length ? held : value
}

/** Shattering and Rademacher complexity on points the reader drags. */
export function ShatteringSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ count: 3, family: 'half-planes' as Family })
  const [moved, setMoved] = useState<Pt[]>(START)
  const pts = useMemo(() => moved.slice(0, v.count), [moved, v.count])
  // Half-planes solve one linear program per labelling (about 0.3 s for 256): the table follows a drag once it rests.
  const settled = useSettled(pts, 150)
  const table = useMemo(() => shatteringTable(settled, v.family), [settled, v.family])
  const rademacher = useMemo(() => {
    const realised = table.labellings.filter((_, i) => table.realised[i])
    const est = empiricalRademacher(realised, { draws: DRAWS, key: keyFromPath(0, 'rademacher') })
    let total = 0
    const running = est.values.map((s, i) => (total += s) / (i + 1))
    return { ...est, running, massart: rademacherBoundFinite(settled.length, Math.log(realised.length)) }
  }, [table, settled.length])
  const pb = usePlayback(table.labellings.length, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [table.labellings.length, pause, seek])
  const at = Math.min(pb.frame, table.labellings.length - 1)
  const y = table.labellings[at] ?? []
  const of = (sign: number) => {
    const idx = pts.flatMap((_, i) => (y[i] === sign ? [i] : []))
    return { x: idx.map((i) => pts[i]?.[0] ?? 0), y: idx.map((i) => pts[i]?.[1] ?? 0) }
  }
  const negative = of(-1)
  const positive = of(1)
  const realisedAt = table.realised[at] === true
  const buildPoints = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          pointLayer([
            { name: 'negative', ...negative, colour: slot(t, 0), size: 22 },
            { name: 'positive', ...positive, colour: slot(t, 1), size: 22 },
          ]),
          pointLayer([
            {
              x: pts.map((p) => p[0]),
              y: pts.map((p) => p[1]),
              labels: pts.map((_, i) => String(i + 1)),
              symbol: 'none',
              labelPosition: 'inside',
              labelColour: t.bg,
              labelWeight: 'bold',
            },
          ]),
        ],
        {
          figure: fig,
          title: `labelling ${at}: ${realisedAt ? 'realisable' : 'not realisable'}`,
          x: { label: 'x₁', limits: [-1.2, 1.2] },
          y: { label: 'x₂', limits: [-1.2, 1.2] },
          aspect: 'equal',
        },
      ),
    [negative, positive, pts, at, realisedAt, t],
  )
  const drawIndex = useMemo(() => Array.from({ length: DRAWS }, (_, i) => i + 1), [])
  const buildRademacher = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'estimate', x: drawIndex, y: rademacher.running, colour: slot(t, 2) },
            {
              name: 'Massart bound',
              x: [1, DRAWS],
              y: [rademacher.massart, rademacher.massart],
              colour: t.fg,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Rademacher estimate as signs are drawn',
          x: { label: 'sign draws', scale: 'log', limits: [1, DRAWS] },
          y: { label: 'Rademacher estimate', limits: [0, 1.2] },
        },
      ),
    [drawIndex, rademacher, t],
  )
  const readouts: ReadoutItem[] = [
    { label: 'realised', value: `${table.count} / ${table.labellings.length}` },
    { label: 'shattered', value: table.shattered ? 'yes' : 'no' },
    { label: 'labelling shown', value: realisedAt ? 'realisable' : 'not realisable' },
    { label: 'Rademacher estimate', value: `${fmt(rademacher.estimate)} ± ${fmt(rademacher.standardError, 1)}` },
    { label: 'Massart √(2 ln|H|/n)', value: fmt(rademacher.massart) },
  ]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={pb}
      title="Shattering and Rademacher complexity"
      purpose="A class shatters a set of points when it realises all 2ⁿ of their labellings; the VC dimension is the largest set it can shatter, and the empirical Rademacher complexity, how well the realised labellings can match random signs, falls from 1 as soon as some labellings are out of reach."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <span className="text-xs font-medium text-muted-foreground">1 · points and class</span>
            <NumberField
              label="points"
              value={v.count}
              onChange={(count) => set({ count })}
              min={1}
              max={8}
              integer
              ladder={[2, 3, 4, 5]}
            />
            <Choice label="class" value={v.family} options={FAMILIES} onChange={(family) => set({ family })} />
          </div>
          <div className="w-full">
            <Player controller={pb} stamp={(f) => `2 · labelling ${f} of ${table.labellings.length - 1}`} />
          </div>
        </div>
      }
      readouts={readouts}
      caption="omai-engine's concept classes decide each labelling (half-planes by a feasibility linear program, rectangles and intervals by the bounding box of the positives); empiricalRademacher averages the max over the realised labellings of (1/n) Σ σᵢ hᵢ over 1000 random sign vectors, and the curve is its running mean. Drag the numbered points; play through the labellings (positive in slot 1, negative in slot 0). Three points in general position are shattered by half-planes; four never are (the two crossing pairs cannot be split); collinear points lose labellings."
    >
      <div className="grid w-full grid-cols-1 gap-3 md:grid-cols-2">
        <ResponsiveChart
          square
          build={buildPoints}
          overlay={
            <DraggablePoints
              points={pts}
              onChange={(next) =>
                setMoved((m) =>
                  m.map((old, j): Pt => {
                    const q = next[j]
                    return q ? [q[0], q[1]] : old
                  }),
                )
              }
              constrain={inBox([-1.1, 1.1], [-1.1, 1.1])}
              labels={pts.map((_, i) => `point ${i + 1}`)}
            />
          }
        />
        <ResponsiveChart aspect={1} build={buildRademacher} />
      </div>
    </FigureFrame>
  )
}
