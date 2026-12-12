import { useCallback, useEffect, useMemo, useState } from 'react'
import { conceptClasses, empiricalRademacher, rademacherBoundFinite } from 'omai-engine/learn'
import { Generator, keyFromPath } from 'omai-engine/random'
import { arange, cumsum, div, toArray, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points as pointLayer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

type Point = [number, number]

/** Half-planes need one linear program per labelling, so they stop at 10 points (1,024 programs). */
const HALF_PLANE_LIMIT = 10
const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')
const clamp = (v: number) => Math.max(0.02, Math.min(0.98, v))

/** omai's concept class for each family; intervals read the first coordinate x₁ only. */
const CLASSES = {
  'half-planes': conceptClasses.halfspaces(2),
  rectangles: conceptClasses.boxes(2),
  intervals: conceptClasses.interval,
} as const
type Family = keyof typeof CLASSES

/**
 * Every labelling of the points (bit i of the index is point i positive), as ±1 labels, with whether the class realises
 * it (the class's own oracle: a feasibility linear program for half-planes, the bounding box of the positives for
 * rectangles and intervals).
 */
function shatteringTable(points: readonly (readonly number[])[], family: Family) {
  const cls = CLASSES[family]
  const input = cls.dimension === 1 ? points.map((p) => [p[0]]) : points
  const n = points.length
  const labellings: number[][] = []
  const realised: boolean[] = []
  for (let mask = 0; mask < 2 ** n; mask++) {
    const positive = Array.from({ length: n }, (_, i) => ((mask >> i) & 1) === 1)
    labellings.push(positive.map((p) => (p ? 1 : -1)))
    realised.push(cls.realises(input, positive))
  }
  const count = realised.filter(Boolean).length
  return { labellings, realised, count, shattered: count === 2 ** n }
}

const FAMILIES: { value: Family; label: string }[] = [
  { value: 'intervals', label: 'intervals on x₁ (VC 2)' },
  { value: 'half-planes', label: 'half-planes (VC 3)' },
  { value: 'rectangles', label: 'axis-aligned rectangles (VC 4)' },
]
const IN_SQUARE = inBox([0.02, 0.98], [0.02, 0.98])

/** The value, once it has stopped changing for `ms`: the estimate runs when a drag or a field settles. */
function useSettled<T>(value: T, ms = 200): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/**
 * A Monte Carlo estimate of the empirical Rademacher complexity of a class's projection on a sample the reader can
 * move, as sign vectors are drawn, beside Massart's bound.
 */
export function RademacherEstimate() {
  const t = useTokens()
  const { values, set } = useParams({ family: 'rectangles' as Family, n: 8, draws: 1000, seed: 1 })
  const { family, draws, seed } = values
  const n = family === 'half-planes' ? Math.min(values.n, HALF_PLANE_LIMIT) : values.n
  const key = `${n}/${seed}`
  const drawn = useMemo(
    () => toArray(new Generator(keyFromPath(0, 'measuring-capacity', 'points', seed)).uniform([n, 2], 0, 1)) as Point[],
    [n, seed],
  )
  // Dragged points belong to one draw of the sample; a new n or seed starts from the new draw.
  const [moved, setMoved] = useState<{ key: string; points: Point[] }>({ key: '', points: [] })
  const points = moved.key === key ? moved.points : drawn

  const latest = useMemo(() => ({ points, family, draws, seed }), [points, family, draws, seed])
  const settled = useSettled(latest)
  const stale = settled !== latest
  const r = useMemo(() => {
    const table = shatteringTable(settled.points, settled.family)
    const realised = table.labellings.filter((_, j) => table.realised[j])
    const est = empiricalRademacher(realised, {
      draws: settled.draws,
      key: keyFromPath(0, 'measuring-capacity', 'signs', settled.seed),
    })
    // The running estimate after each draw: the mean of the suprema so far.
    const running = toFlat(div(cumsum(est.values), arange(1, est.values.length + 1)))
    return {
      ...est,
      running,
      massart: rademacherBoundFinite(settled.points.length, Math.log(realised.length)),
      projections: realised.length,
      all: table.labellings.length,
    }
  }, [settled])
  const steps = useMemo(() => Float64Array.from({ length: r.running.length }, (_, i) => i + 1), [r.running.length])

  const buildSample = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          pointLayer([
            { name: 'points', x: points.map((q) => q[0]), y: points.map((q) => q[1]), colour: t.tab0, size: 14 },
          ]),
        ],
        {
          figure: fig,
          title: 'sample',
          aspect: 'equal',
          x: { label: 'x₁', limits: [0, 1] },
          y: { label: 'x₂', limits: [0, 1] },
        },
      ),
    [points, t],
  )
  const top = Math.max(10, draws)
  const buildEstimate = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'running estimate',
              x: steps,
              y: r.running,
              colour: t.tab1,
              width: 2,
              opacity: stale ? 0.4 : 1,
            },
            { name: 'Massart bound', x: [1, top], y: [r.massart, r.massart], colour: t.fg, width: 2, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          title: 'estimate as signs are drawn',
          x: { label: 'sign draws K', limits: [1, top], scale: 'log' },
          y: { label: 'estimated complexity', limits: [0, 1.3] },
        },
      ),
    [steps, r, stale, top, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Estimating the empirical Rademacher complexity"
      controls={
        <>
          <Select label="class" value={family} options={FAMILIES} onChange={(v) => set({ family: v })} />
          <NumberField
            label="points n"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={2}
            max={12}
            integer
            ladder={[4, 8, 10, 12]}
            slider={false}
          />
          <NumberField
            label="sign draws K"
            value={draws}
            onChange={(v) => set({ draws: v })}
            min={10}
            max={20_000}
            integer
            log
            ladder={[100, 1000, 10_000]}
            slider={false}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'labellings realised', value: `${r.projections} of ${r.all}` },
        { label: 'estimate ± standard error', value: `${fmt(r.estimate)} ± ${fmt(r.standardError)}` },
        { label: 'Massart √(2 ln N / n)', value: fmt(r.massart) },
      ]}
      caption="Left: the sample. Drag the points; bunching them or lining them up removes labellings the class can realise. Right: the running Monte Carlo estimate of the empirical Rademacher complexity, the average over sign draws of the best correlation (1/n) Σ σᵢ h(xᵢ) over the realised labellings, which equals 1 − 2 × the smallest error on the random signs. The dashed line is Massart's bound for the N realised labellings, and the top of the chart is 1, the value for a class that fits every sign pattern. The engine enumerates the labellings exactly (shatteringTable), so the estimate is that of an exact ERM."
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildSample}
          overlay={
            <DraggablePoints
              points={points}
              constrain={IN_SQUARE}
              colour={t.tab0}
              labels={points.map((_, i) => `${i + 1}`)}
              onChange={(pts) => setMoved({ key, points: pts.map((p): Point => [clamp(p[0]), clamp(p[1])]) })}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={350 / 280} build={buildEstimate} />
      </div>
    </FigureFrame>
  )
}
