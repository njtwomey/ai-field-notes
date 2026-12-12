import { useCallback, useMemo, useState } from 'react'
import { zscore } from 'omai-engine/stats'
import {
  cos,
  fromStorage,
  item,
  linspace,
  matmul,
  mean,
  mul,
  ones,
  sin,
  stack,
  tensor,
  toFlat,
  type Value,
} from 'omai-engine/tensor'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { Controls, Readouts, ResponsiveChart, Toggle, useTokens } from 'omai-render/react'
import { isTabularData, toggled, useClassTable, type ClassTableInput, type TabularData } from './class-table'
import { ClassLegend, classColour } from './ClassLegend'
import { registerKind, registerView } from './registry'

export type AndrewsCurvesPanelProps = ClassTableInput & {
  /** Standardise each feature before the projection (default true). */
  standardise?: boolean
  /** Rows drawn; above this a class-stratified sample is drawn (default 1000). */
  maxRows?: number
}

const POINTS = 121
const T_RANGE: [number, number] = [-Math.PI, Math.PI]

/**
 * The Andrews basis at the points t, `[d, P]`: 1/√2, sin t, cos t, sin 2t, cos 2t, … (one row per feature), from
 * omai-engine's sin and cos. Rows times this matrix are the curves.
 */
function andrewsBasis(d: number, t: Value): Value {
  const p = t.shape[0] ?? 0
  const rows: Value[] = [mul(ones([p]), Math.SQRT1_2)]
  for (let j = 1; j < d; j++) {
    const k = Math.ceil(j / 2)
    rows.push(j % 2 === 1 ? sin(mul(t, k)) : cos(mul(t, k)))
  }
  return stack(rows)
}

/**
 * Andrews curves: each row becomes the finite Fourier series f(t) = x₁/√2 + x₂ sin t + x₃ cos t + x₄ sin 2t + …,
 * drawn thin in its class's colour, with each class's mean curve bold. Distances between curves (in L²) are
 * proportional to distances between rows, so classes that separate in the features separate as bands of curves. The
 * first features set the lowest frequencies, so the order of features changes the picture but not the distances.
 * The curves are the rows (z-scored by omai-engine `zscore` when standardising) times the basis matrix (`matmul`).
 */
export function AndrewsCurvesPanel({
  data,
  x,
  y,
  featureNames,
  labelNames,
  standardise: initialStandardise = true,
  maxRows = 1000,
}: AndrewsCurvesPanelProps) {
  const tk = useTokens()
  const table = useClassTable({ data, x, y, featureNames, labelNames }, maxRows)
  const { n, d, k, labels, columns } = table
  const [scaled, setScaled] = useState(initialStandardise)
  const [hidden, setHidden] = useState<ReadonlySet<number>>(() => new Set())

  const { t, rows, means } = useMemo(() => {
    const cols = scaled ? columns.map((c) => toFlat(zscore(c))) : columns.map((c) => Array.from(c))
    const flat = new Float64Array(n * d)
    for (let i = 0; i < n; i++) for (let j = 0; j < d; j++) flat[i * d + j] = cols[j]?.[i] ?? 0
    const grid = linspace(T_RANGE[0], T_RANGE[1], POINTS)
    const basis = andrewsBasis(d, grid)
    const curves = n > 0 ? toFlat(matmul(fromStorage(flat, [n, d], 'float64'), basis)) : []
    // The curve of the class mean is the mean of the class's curves: the map is linear.
    const centres = Array.from({ length: k }, (_, c) => {
      const mine = cols.map((v) => {
        const members = v.filter((_, i) => labels[i] === c)
        return members.length ? item(mean(tensor(members))) : Number.NaN
      })
      return toFlat(matmul(tensor([mine]), basis))
    })
    return { t: toFlat(grid), rows: curves, means: centres }
  }, [columns, scaled, n, d, k, labels])

  const series = useMemo(() => {
    type Line = { name: string; x: number[]; y: number[]; c: number; thin: boolean }
    const out: Line[] = []
    const m = t.length
    for (let c = 0; c < k; c++) {
      if (hidden.has(c)) continue
      // Every row of the class as one line series, rows separated by a NaN gap.
      const xs: number[] = []
      const ys: number[] = []
      for (let i = 0; i < n; i++) {
        if (labels[i] !== c) continue
        for (let j = 0; j < m; j++) {
          xs.push(t[j] ?? 0)
          ys.push(rows[i * m + j] ?? Number.NaN)
        }
        xs.push(Number.NaN)
        ys.push(Number.NaN)
      }
      out.push({ name: table.labelNames[c] ?? `class ${c}`, x: xs, y: ys, thin: true, c })
    }
    for (let c = 0; c < k; c++)
      if (!hidden.has(c))
        out.push({ name: `${table.labelNames[c] ?? `class ${c}`} mean`, x: t, y: means[c] ?? [], c, thin: false })
    return out
  }, [t, rows, means, n, k, labels, hidden, table.labelNames])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            series.map((s) => ({
              name: s.name,
              x: s.x,
              y: s.y,
              colour: classColour(tk, s.c),
              width: s.thin ? 0.6 : 2.5,
              opacity: s.thin ? 0.35 : 1,
            })),
          ),
        ],
        { figure: fig, legend: false, x: { label: 't', limits: T_RANGE }, y: { label: 'f(t)' } },
      ),
    [series, tk],
  )

  const counts = useMemo(() => {
    const out = new Array<number>(k).fill(0)
    for (const c of labels) out[c] = (out[c] ?? 0) + 1
    return out
  }, [labels, k])

  return (
    <div className="flex min-w-0 flex-col gap-3">
      <Controls>
        <Toggle label="standardise each feature first" value={scaled} onChange={setScaled} />
      </Controls>
      {table.labelled && (
        <div className="flex flex-col gap-1">
          <div className="text-xs text-muted-foreground">classes (click to hide or show)</div>
          <ClassLegend
            names={table.labelNames}
            counts={counts}
            hidden={hidden}
            onToggle={(c) => setHidden((h) => toggled(h, c))}
          />
        </div>
      )}
      <ResponsiveChart aspect={720 / 280} build={build} />
      <Readouts
        items={[
          { label: 'rows', value: table.total > n ? `${n} drawn of ${table.total} (stratified sample)` : String(n) },
        ]}
      />
    </div>
  )
}

registerKind('dataset', isTabularData)
registerView<TabularData>({
  key: 'dataset/andrews',
  kind: 'dataset',
  description: 'Andrews curves: each row as a Fourier series, thin per row and bold per class mean.',
  title: (d) => `Andrews curves: ${d.meta.name || 'data'}`,
  render: (d) => <AndrewsCurvesPanel data={d} />,
})
