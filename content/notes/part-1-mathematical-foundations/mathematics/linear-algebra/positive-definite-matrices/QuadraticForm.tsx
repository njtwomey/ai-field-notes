import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { eigh } from 'omai-engine/numerics/linalg'
import { linspace, toArray, toFlat } from 'omai-engine/tensor'
import { cartesian, heatmap, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

type Vec2 = [number, number]

/**
 * The eigenpairs of the symmetric 2 × 2 matrix [[p, q], [q, r]], the larger eigenvalue first. omai's `eigh` returns
 * them ascending with the eigenvectors as columns. Each eigenvector is signed so that its larger-magnitude component is
 * positive; at a tie (eigenvectors at ±45°) the first takes a positive x and the second a positive y, as the figure was
 * drawn before.
 */
function eigenpairs(p: number, q: number, r: number): { values: Vec2; vectors: [Vec2, Vec2] } {
  const { eigenvalues, eigenvectors } = eigh([
    [p, q],
    [q, r],
  ])
  const [small, large] = toFlat(eigenvalues)
  const v = toArray(eigenvectors) as number[][]
  const signed = (w: Vec2, onTie: 0 | 1): Vec2 => {
    const gap = Math.abs(w[0]) - Math.abs(w[1])
    const lead = Math.abs(gap) < 1e-12 ? w[onTie] : gap > 0 ? w[0] : w[1]
    return lead < 0 ? [-w[0], -w[1]] : w
  }
  return {
    values: [large, small],
    vectors: [signed([v[0][1], v[1][1]], 0), signed([v[0][0], v[1][0]], 1)],
  }
}

const GRID = toFlat(linspace(-2, 2, 41))
const ENTRY = { min: -2, max: 2, step: 0.05 }

function classify(l1: number, l2: number): string {
  const eps = 1e-9
  if (l2 > eps) return 'positive definite'
  if (l2 > -eps && l1 > eps) return 'positive semi-definite'
  if (l1 < -eps) return 'negative definite'
  if (l1 < eps && l2 < -eps) return 'negative semi-definite'
  if (Math.abs(l1) < eps && Math.abs(l2) < eps) return 'zero'
  return 'indefinite'
}

/** The quadratic form xᵀAx of a symmetric 2×2 matrix: a bowl, a trough, a saddle or an upside-down bowl. */
export function QuadraticForm() {
  const tk = useTokens()
  const { values: state, set } = useParams({ a: 1.5, b: 0.5, c: 1 })
  const { a, b, c } = state

  const r = useMemo(() => {
    const z = GRID.map((y) => GRID.map((x) => a * x * x + 2 * b * x * y + c * y * y))
    const peak = Math.max(...z.flat().map(Math.abs), 1e-9)
    const eig = eigenpairs(a, b, c)
    return { z, peak, eig }
  }, [a, b, c])

  const [l1, l2] = r.eig.values
  const [v1, v2] = r.eig.vectors
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(r.z, {
            x: GRID,
            y: GRID,
            ramp: [...palette.diverging.negative, palette.diverging.midpoint[tk.mode], ...palette.diverging.positive],
            centre: 0,
            range: [-r.peak, r.peak],
            label: 'xᵀAx',
          }),
          vectorField(
            [
              { from: [0, 0], to: [1.5 * v1[0], 1.5 * v1[1]], magnitude: 1 },
              { from: [0, 0], to: [1.5 * v2[0], 1.5 * v2[1]], magnitude: 1 },
            ],
            { colour: tk.fg, head: 10, width: 2 },
          ),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁' }, y: { label: 'x₂' } },
      ),
    [r, v1, v2, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The quadratic form $x^\top A x$"
      caption="Set the entries of the symmetric matrix $A = [[a, b], [b, c]]$. Colour shows $x^\top A x$: red is positive, blue is negative. The arrows are the eigenvectors. Along each one the form grows like $\lambda_i$ times the squared distance, so the signs of the two eigenvalues decide the shape. Both positive gives a bowl; one zero gives a trough; opposite signs give a saddle."
      controls={
        <>
          <NumberField label="a" value={a} onChange={(v) => set({ a: v })} {...ENTRY} />
          <NumberField label="b (off-diagonal)" value={b} onChange={(v) => set({ b: v })} {...ENTRY} />
          <NumberField label="c" value={c} onChange={(v) => set({ c: v })} {...ENTRY} />
        </>
      }
      readouts={[
        { label: 'eigenvalues', value: `${formatNumber(l1)}, ${formatNumber(l2)}` },
        { label: 'leading minors', value: `${formatNumber(a)}, ${formatNumber(a * c - b ** 2)}` },
        { label: 'A is', value: classify(l1, l2) },
      ]}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart aspect={1.2} build={build} />
      </div>
    </FigureFrame>
  )
}
