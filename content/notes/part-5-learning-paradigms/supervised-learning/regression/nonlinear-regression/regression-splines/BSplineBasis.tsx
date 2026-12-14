import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import { bsplineDesign, knotVector } from '../_shared/splines'

// The grid stops just short of 1: at the right end the lower-degree functions of the recursion sit on an empty span.
const GRID = Array.from(toFlat(linspace(0, 1 - 1e-9, 241)))
type DegreeKey = '0' | '1' | '2' | '3'
const DEGREES: { value: DegreeKey; label: string }[] = [
  { value: '0', label: '0 (steps)' },
  { value: '1', label: '1 (hats)' },
  { value: '2', label: '2' },
  { value: '3', label: '3 (cubic)' },
]
const even = (k: number) => Array.from({ length: k }, (_, i) => (i + 1) / (k + 1))

/** The ramp (x − tⱼ)/(tⱼ₊q − tⱼ) of the Cox–de Boor recursion, 0 where the knots coincide. */
const ramp = (x: number, a: number, b: number) => (b > a ? (x - a) / (b - a) : 0)

export function BSplineBasis() {
  const t = useTokens()
  const [knots, setKnots] = useState(() => [0.2, 0.45, 0.7])
  const { values: p, set } = useParams({
    degree: '3' as DegreeKey,
    j: 2,
    recursion: true as boolean,
    sum: true as boolean,
  })
  const q = Number(p.degree)

  // Knot vector clamped for degree q: each boundary repeated q + 1 times. It has K + q + 1 basis functions.
  const tv = useMemo(() => knotVector(knots, 0, 1, q), [knots, q])
  const size = tv.length - q - 1
  const j = Math.min(Math.max(0, p.j), size - 1)

  const curves = useMemo(() => {
    const B = bsplineDesign(GRID, tv, q)
    const column = (M: number[][], c: number) => M.map((row) => row[c] ?? 0)
    const all = {
      x: Array.from({ length: size }, () => [...GRID, NaN]).flat(),
      y: Array.from({ length: size }, (_, c) => [...column(B, c), NaN]).flat(),
    }
    const total = B.map((row) => row.reduce((s, v) => s + v, 0))
    // The two terms of the recursion for B_{j,q}, from the degree q − 1 functions on the same knot vector.
    let left: number[] = []
    let right: number[] = []
    if (q > 0) {
      const lower = bsplineDesign(GRID, tv, q - 1)
      left = GRID.map((x, i) => ramp(x, tv[j], tv[j + q]) * (lower[i][j] ?? 0))
      right = GRID.map((x, i) => (1 - ramp(x, tv[j + 1], tv[j + q + 1])) * (lower[i][j + 1] ?? 0))
    }
    return { all, total, selected: column(B, j), left, right }
  }, [tv, q, size, j])

  const moveKnot = (i: number) => (x: number) =>
    setKnots((ks) => ks.map((v, k) => (k === i ? Math.min(Math.max(x, 0.02), 0.98) : v)))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'all basis functions', ...curves.all, colour: t.muted, width: 1 },
            ...(p.sum
              ? [{ name: 'sum of all', x: GRID, y: curves.total, colour: t.fg, dash: 'dashed' as const, width: 1 }]
              : []),
            ...(p.recursion && q > 0
              ? [
                  { name: 'left term', x: GRID, y: curves.left, colour: t.tab2, dash: 'dashed' as const },
                  { name: 'right term', x: GRID, y: curves.right, colour: t.tab3, dash: 'dashed' as const },
                ]
              : []),
            { name: `$B_{${j},${q}}$`, x: GRID, y: curves.selected, colour: t.tab1, width: 2.5 },
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: [0, 1] }, y: { label: '$B(x)$', limits: [-0.05, 1.1] } },
      ),
    [curves, p.sum, p.recursion, q, j, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The B-spline basis and its recursion"
      caption="The B-splines (grey) of the chosen degree $q$ on knots at 0 and 1 (each repeated $q + 1$ times) and the interior knots, whose vertical lines can be dragged. The highlighted function $B_{j,q}$ (orange) is the sum of the two dashed terms (green and amber): the degree $q - 1$ functions $B_{j,q-1}$ and $B_{j+1,q-1}$, each multiplied by a linear ramp. Each function is nonzero over at most $q + 1$ knot intervals, and the functions always sum to 1 between 0 and 1 (dashed ink)."
      controls={
        <>
          <Choice label="degree $q$" value={p.degree} options={DEGREES} onChange={(v) => set({ degree: v })} />
          <NumberField
            label="highlighted function $j$"
            integer
            value={j}
            onChange={(v) => set({ j: v })}
            min={0}
            max={size - 1}
          />
          <NumberField
            label="interior knots $K$"
            integer
            value={knots.length}
            onChange={(k) => setKnots(even(k))}
            min={1}
            max={8}
            ladder={[1, 3, 5, 8]}
          />
          <Toggle label="recursion terms" value={p.recursion} onChange={(v) => set({ recursion: v })} />
          <Toggle label="sum of all functions" value={p.sum} onChange={(v) => set({ sum: v })} />
        </>
      }
      readouts={[
        { label: 'basis functions K + q + 1', value: String(size) },
        { label: 'support of Bⱼ', value: `[${formatNumber(tv[j])}, ${formatNumber(tv[j + q + 1])}]` },
        { label: 'largest value of Bⱼ', value: formatNumber(Math.max(...curves.selected)) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.3}
        build={build}
        overlay={
          <>
            {knots.map((k, i) => (
              <DraggableLine
                colour={t.tab0}
                key={i}
                axis="x"
                value={k}
                onChange={moveKnot(i)}
                min={0.02}
                max={0.98}
                label="knot"
              />
            ))}
          </>
        }
      />
    </FigureFrame>
  )
}
