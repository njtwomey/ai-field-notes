import { useCallback, useMemo } from 'react'
import { conceptClasses, empiricalRademacher, rademacherBoundFinite } from 'omai-engine/learn'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const DRAWS = 500
/** Half-planes need one linear program per labelling, so they stop at 10 points (1,024 programs). */
const HALF_PLANE_LIMIT = 10
const fmt = (v: number) => formatNumber(Number(v.toPrecision(3)))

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

/**
 * The labellings of the first k points that the class realises, for k = 1, …, n, read off the table of all n points:
 * a labelling of the first k points is realised exactly when some realised labelling of all n points restricts to it
 * (the hypothesis that realises it labels the other points somehow).
 */
function prefixLabellings(table: ReturnType<typeof shatteringTable>, n: number): number[][][] {
  return Array.from({ length: n }, (_, i) => {
    const k = i + 1
    const seen = new Set<number>()
    table.realised.forEach((ok, mask) => {
      if (ok) seen.add(mask % 2 ** k)
    })
    return [...seen].map((mask) => Array.from({ length: k }, (_, j) => (Math.floor(mask / 2 ** j) % 2 === 1 ? 1 : -1)))
  })
}

const FAMILIES: { value: Family; label: string }[] = [
  { value: 'intervals', label: 'intervals on x₁ (VC 2)' },
  { value: 'half-planes', label: 'half-planes (VC 3)' },
  { value: 'rectangles', label: 'axis-aligned rectangles (VC 4)' },
]

/**
 * The empirical Rademacher complexity of the projection of a class on the first k of n random points, measured by
 * Monte Carlo over sign vectors, beside Massart's bound √(2 ln |A| / k) for k = 1, …, n.
 */
export function MassartBound() {
  const t = useTokens()
  const { values, set } = useParams({ family: 'intervals' as Family, n: 12, seed: 1 })
  const { family, seed } = values
  const n = family === 'half-planes' ? Math.min(values.n, HALF_PLANE_LIMIT) : values.n
  const rows = useMemo(
    () => toArray(new Generator(keyFromPath(0, 'massart', 'points', seed)).uniform([n, 2], -1, 1)) as number[][],
    [n, seed],
  )
  const curve = useMemo(() => {
    const sizes: number[] = []
    const estimate: number[] = []
    const lower: number[] = []
    const upper: number[] = []
    const massart: number[] = []
    const projection: number[] = []
    const prefixes = prefixLabellings(shatteringTable(rows, family), rows.length)
    prefixes.forEach((realised, i) => {
      const r = empiricalRademacher(realised, { draws: DRAWS, key: keyFromPath(0, 'massart', 'signs', seed, i) })
      sizes.push(i + 1)
      estimate.push(r.estimate)
      lower.push(r.estimate - 2 * r.standardError)
      upper.push(r.estimate + 2 * r.standardError)
      massart.push(rademacherBoundFinite(i + 1, Math.log(realised.length)))
      projection.push(realised.length)
    })
    return { sizes, estimate, lower, upper, massart, projection }
  }, [rows, family, seed])
  const last = curve.sizes.length - 1
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { x: [0.5, 12.5], y: [1, 1], colour: t.muted, width: 1, opacity: 0.45, dash: 'dashed' },
            { name: 'measured − 2 s.e.', x: curve.sizes, y: curve.lower, colour: t.tab0, width: 1, opacity: 0.45 },
            { name: 'measured + 2 s.e.', x: curve.sizes, y: curve.upper, colour: t.tab0, width: 1, opacity: 0.45 },
            { name: 'measured', x: curve.sizes, y: curve.estimate, colour: t.tab0, width: 2 },
          ]),
          points([{ name: 'measured', x: curve.sizes, y: curve.estimate, colour: t.tab0, size: 10 }]),
          lines([
            { name: "Massart's bound", x: curve.sizes, y: curve.massart, colour: t.fg, width: 2, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'points k', limits: [0.5, 12.5] },
          y: { label: 'empirical Rademacher complexity', limits: [0, 1.3] },
        },
      ),
    [curve, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Massart's bound against the measured complexity"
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
            ladder={[6, 10, 12]}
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
        { label: 'labellings realised, |A|', value: `${curve.projection[last]} of ${2 ** n}` },
        { label: 'measured', value: fmt(curve.estimate[last]) },
        { label: 'Massart √(2 ln|A|/n)', value: fmt(curve.massart[last]) },
      ]}
      caption={`n points are drawn uniformly on the square [−1, 1]²; for each k the engine's shatteringTable finds the labellings A the class realises on the first k points, and empiricalRademacher estimates E max over A of (1/k) Σ σᵢ aᵢ from ${DRAWS} random sign vectors (the band is ± 2 standard errors). The dashed curve is Massart's bound √(2 ln|A|/k) for vectors of norm √k. A class that realises every labelling has complexity exactly 1 (the thin dashed line), and Massart's bound is then √(2 ln 2) ≈ 1.18. Below the VC dimension the bound exceeds 1 and says nothing; it falls below 1 only once ln|A| is small next to k. Half-planes stop at ${HALF_PLANE_LIMIT} points.`}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
