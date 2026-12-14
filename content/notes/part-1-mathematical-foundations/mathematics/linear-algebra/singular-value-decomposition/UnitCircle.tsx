import { useCallback, useMemo } from 'react'
import { svd } from 'omai-engine/numerics/linalg'
import { linspace, toArray, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

type Vec2 = [number, number]

/**
 * The SVD of a 2 × 2 matrix as pairs: `s` descending, `u[j]` and `v[j]` the j-th left and right singular vectors.
 * omai's `svd` signs the columns of U; each pair is re-signed so that the larger-magnitude component of v[j] is
 * positive, the convention the figure was drawn with.
 */
function svd2x2(m: number[][]): { s: Vec2; u: [Vec2, Vec2]; v: [Vec2, Vec2] } {
  const r = svd(m)
  const [s1, s2] = toFlat(r.s)
  const u = toArray(r.u) as number[][]
  const vh = toArray(r.vh) as number[][]
  const pair = (j: number) => {
    const v = vh[j]
    const sign = (Math.abs(v[0]) >= Math.abs(v[1]) ? v[0] : v[1]) < 0 ? -1 : 1
    return { u: [sign * u[0][j], sign * u[1][j]] as Vec2, v: [sign * v[0], sign * v[1]] as Vec2 }
  }
  const [p, q] = [pair(0), pair(1)]
  return { s: [s1, s2], u: [p.u, q.u], v: [p.v, q.v] }
}

const R = 3.5
const ENTRY = { min: -2, max: 2, step: 0.05 }
const keep = chain(onGrid(0.05), inBox([-2, 2], [-2, 2]))

/** A 2×2 matrix maps the unit circle to an ellipse whose axes are σ₁u₁ and σ₂u₂. */
export function UnitCircle() {
  const { values: state, set } = useParams({ a: 1.5, b: 1, c: 0.4, d: 1.2 })
  const tk = useTokens()
  const [a, b, c, d] = [state.a, state.b, state.c, state.d]

  const r = useMemo(() => {
    const t = toFlat(linspace(0, 2 * Math.PI, 121))
    const circle = { x: t.map(Math.cos), y: t.map(Math.sin) }
    const ellipse = {
      x: t.map((s) => a * Math.cos(s) + b * Math.sin(s)),
      y: t.map((s) => c * Math.cos(s) + d * Math.sin(s)),
    }
    const sv = svd2x2([
      [a, b],
      [c, d],
    ])
    return { svd: sv, circle, ellipse }
  }, [a, b, c, d])

  const { s, u, v } = r.svd
  // The columns of A are the images of the basis vectors: A e₁ = (a, c) and A e₂ = (b, d). Dragging one sets a column.
  const rank = s[1] > 1e-9 ? 2 : s[0] > 1e-9 ? 1 : 0

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'unit circle', ...r.circle, colour: tk.tab0, dash: 'dashed' },
            { name: 'image of the circle, A x', ...r.ellipse, colour: tk.tab1 },
          ]),
          points([
            { name: 'right singular vectors vᵢ', x: v.map((w) => w[0]), y: v.map((w) => w[1]), colour: tk.tab0 },
          ]),
          vectorField(
            [
              { from: [0, 0], to: [s[0] * u[0][0], s[0] * u[0][1]], magnitude: 1 },
              { from: [0, 0], to: [s[1] * u[1][0], s[1] * u[1][1]], magnitude: 1 },
            ],
            { colour: tk.fg, head: 10, width: 2 },
          ),
          points([{ x: [a, b], y: [c, d], labels: ['A e₁', 'A e₂'], symbol: 'none', labelOffset: [6, -10] }]),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁', limits: [-R, R] }, y: { label: 'x₂', limits: [-R, R] } },
      ),
    [r, s, u, v, a, b, c, d, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Every matrix turns circles into ellipses"
      caption="Set the entries of $A = [[a, b], [c, d]]$. The dashed unit circle maps to the solid ellipse. The points $v_i$ on the circle are the right singular vectors; $A$ sends them to the arrows $\sigma_i u_i$, the ellipse's semi-axes. Make the rows proportional and the ellipse collapses to a segment: the matrix loses rank. The two round handles are the columns of $A$, the images $Ae_1 = (a, c)$ and $Ae_2 = (b, d)$; drag them to set the matrix."
      controls={
        <>
          <NumberField label="a" value={a} onChange={(v) => set({ a: v })} {...ENTRY} />
          <NumberField label="b" value={b} onChange={(v) => set({ b: v })} {...ENTRY} />
          <NumberField label="c" value={c} onChange={(v) => set({ c: v })} {...ENTRY} />
          <NumberField label="d" value={d} onChange={(v) => set({ d: v })} {...ENTRY} />
        </>
      }
      readouts={[
        { label: 'σ₁', value: formatNumber(s[0]) },
        { label: 'σ₂', value: formatNumber(s[1]) },
        { label: '|det A| = σ₁σ₂', value: formatNumber(Math.abs(a * d - b * c)) },
        { label: 'condition number σ₁/σ₂', value: s[1] > 1e-9 ? formatNumber(s[0] / s[1]) : '∞' },
        { label: 'rank', value: rank },
      ]}
    >
      {/* Equal-aspect charts take their height from their width; keep square plots a readable size. */}
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[
                [a, c],
                [b, d],
              ]}
              onChange={([e1, e2]) => set({ a: e1[0], c: e1[1], b: e2[0], d: e2[1] })}
              constrain={keep}
              colour={tk.tab2}
              labels={['A e₁', 'A e₂']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
