import { useCallback, useMemo } from 'react'
import type { Point2 } from 'omai-engine/numerics/geometry'
import { norm, svd } from 'omai-engine/numerics/linalg'
import { item, linspace, toArray, toFlat } from 'omai-engine/tensor'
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

/** The spectral norm as the longest stretch of the unit circle, beside the Frobenius and nuclear norms. */
export function MatrixGain() {
  const { values: state, set } = useParams({ a: 1.5, b: -0.5, c: 0.8, d: 1 })
  const tk = useTokens()
  const [a, b, c, d] = [state.a, state.b, state.c, state.d]

  const r = useMemo(() => {
    const t = toFlat(linspace(0, 2 * Math.PI, 121))
    const A = [
      [a, b],
      [c, d],
    ]
    const sv = svd2x2(A)
    const [s1, s2] = sv.s
    const v1 = sv.v[0]
    const top: [number, number] = [s1 * sv.u[0][0], s1 * sv.u[0][1]]
    return {
      circle: { x: t.map(Math.cos), y: t.map(Math.sin) },
      image: {
        x: t.map((s) => a * Math.cos(s) + b * Math.sin(s)),
        y: t.map((s) => c * Math.cos(s) + d * Math.sin(s)),
      },
      v1,
      top,
      spectral: s1,
      frobenius: item(norm(A, 'fro')),
      nuclear: s1 + s2,
      one: item(norm(A, 1)),
      inf: item(norm(A, Infinity)),
    }
  }, [a, b, c, d])

  // The columns of A are the images of e₁ and e₂; dragging one sets that column.
  const columns: Point2[] = [
    [a, c],
    [b, d],
  ]

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'unit circle', ...r.circle, colour: tk.tab0, dash: 'dashed' },
            { name: 'image $A x$ of the circle', ...r.image, colour: tk.tab1 },
          ]),
          points([{ name: 'most-stretched input $v_1$', x: [r.v1[0]], y: [r.v1[1]], colour: tk.tab0 }]),
          vectorField([{ from: [0, 0], to: r.top, magnitude: 1 }], { colour: tk.fg, head: 10, width: 2 }),
          points([{ x: [a, b], y: [c, d], labels: ['$A e_1$', '$A e_2$'], symbol: 'none', labelOffset: [6, -10] }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-R, R] },
          y: { label: '$x_2$', limits: [-R, R] },
        },
      ),
    [r, a, b, c, d, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="How far a matrix can stretch a vector"
      caption="$A = [[a, b], [c, d]]$ maps the dashed unit circle to the solid ellipse. The arrow is the longest semi-axis: its length is the spectral norm $\|A\|_2$, reached at the input $v_1$ marked on the circle. The Frobenius norm is never smaller than the spectral norm, and equals it only when the ellipse is flat, a matrix of rank 1. The round handles are the columns of $A$; drag them or use the sliders."
      controls={
        <>
          <NumberField label="$a$" value={a} onChange={(v) => set({ a: v })} {...ENTRY} />
          <NumberField label="$b$" value={b} onChange={(v) => set({ b: v })} {...ENTRY} />
          <NumberField label="$c$" value={c} onChange={(v) => set({ c: v })} {...ENTRY} />
          <NumberField label="$d$" value={d} onChange={(v) => set({ d: v })} {...ENTRY} />
        </>
      }
      readouts={[
        { label: 'spectral $\\|A\\|_2 = \\sigma_1$', value: formatNumber(r.spectral) },
        { label: 'Frobenius $\\|A\\|_F$', value: formatNumber(r.frobenius) },
        { label: 'nuclear $\\|A\\|_* = \\sigma_1 + \\sigma_2$', value: formatNumber(r.nuclear) },
        { label: '$\\|A\\|_1$ (column sums)', value: formatNumber(r.one) },
        { label: '$\\|A\\|_\\infty$ (row sums)', value: formatNumber(r.inf) },
      ]}
    >
      {/* Equal-aspect charts take their height from their width; keep square plots a readable size. */}
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={columns}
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
