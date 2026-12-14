import { useCallback, useMemo, useState } from 'react'
import { cartesian, contours, histogram, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggablePoints, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { sampleGrid } from './contours'

type Vec2 = [number, number]
type Vec3 = [number, number, number]

/** The probability simplex drawn as an equilateral triangle: vertex i is the distribution with pᵢ = 1. */
const H = Math.sqrt(3) / 2
const VERTICES: Vec2[] = [
  [0, 0],
  [1, 0],
  [0.5, H],
]
const toPlane = (p: Vec3): Vec2 => [p[1] + 0.5 * p[2], H * p[2]]
function toSimplex([x, y]: readonly [number, number]): Vec3 {
  const p3 = y / H
  const p2 = x - 0.5 * p3
  return [1 - p2 - p3, p2, p3]
}
/** Keep a dragged point inside the simplex, away from the edges where log p is −∞. */
function clampToSimplex(p: Vec3): Vec3 {
  const floor = 0.01
  const q = p.map((v) => Math.max(v, floor))
  const total = q[0] + q[1] + q[2]
  return q.map((v) => v / total) as Vec3
}

const TRIANGLE = { x: [0, 1, 0.5, 0], y: [0, 0, H, 0] }
const X_RANGE: [number, number] = [-0.08, 1.08]
const Y_RANGE: [number, number] = [-0.08, H + 0.08]
/** Contours at fixed drops below the maximum log-likelihood. */
const DROPS = [0.5, 1, 2, 4, 8, 16]
const COUNT = { min: 1, max: 30, step: 1, integer: true }

export function SimplexLikelihood() {
  const tokens = useTokens()
  const { values: state, set } = useParams({ n1: 6, n2: 3, n3: 1 })
  const [p, setP] = useState<Vec3>([0.3, 0.3, 0.4])
  const n: Vec3 = [state.n1, state.n2, state.n3]
  const total = n[0] + n[1] + n[2]
  const mle: Vec3 = [n[0] / total, n[1] / total, n[2] / total]
  const loglik = (q: Vec3) => n[0] * Math.log(q[0]) + n[1] * Math.log(q[1]) + n[2] * Math.log(q[2])
  const best = loglik(mle)
  const value = loglik(p)

  const [c1, c2, c3] = n
  const analysis = useMemo(() => {
    const ll = (x: number, y: number) => {
      const q = toSimplex([x, y])
      return q.some((v) => v <= 0) ? NaN : c1 * Math.log(q[0]) + c2 * Math.log(q[1]) + c3 * Math.log(q[2])
    }
    const grid = sampleGrid(ll, X_RANGE, Y_RANGE, 121)
    const N = c1 + c2 + c3
    const top = ll(...toPlane([c1 / N, c2 / N, c3 / N]))
    const background = contours(grid.z, {
      x: grid.xs,
      y: grid.ys,
      levels: DROPS.map((d) => top - d),
      colour: tokens.muted,
      labels: false,
      name: 'contours of ℓ(p)',
    })
    return { grid, background }
  }, [c1, c2, c3, tokens])

  // Partial derivatives nᵢ/pᵢ. The Lagrange condition says they all equal λ; their mean is the least-squares λ.
  const partials: Vec3 = [n[0] / p[0], n[1] / p[1], n[2] / p[2]]
  const lambda = (partials[0] + partials[1] + partials[2]) / 3
  const tangent: Vec3 = [partials[0] - lambda, partials[1] - lambda, partials[2] - lambda]
  const residual = Math.hypot(...tangent)
  const [px, py] = toPlane(p)
  // The tangent part of ∇ℓ, drawn in the plane of the triangle: the direction in which ℓ rises within the simplex.
  const [tx, ty] = [0, 1].map(
    (k) => tangent[0] * VERTICES[0][k] + tangent[1] * VERTICES[1][k] + tangent[2] * VERTICES[2][k],
  )

  const buildSimplex = useCallback(
    (fig: Figure) => {
      const N = c1 + c2 + c3
      const [mx, my] = toPlane([c1 / N, c2 / N, c3 / N])
      const len = Math.hypot(tx, ty)
      return cartesian(
        [
          analysis.background,
          lines([{ name: 'simplex p₁ + p₂ + p₃ = 1', ...TRIANGLE, colour: tokens.tab0 }]),
          contours(analysis.grid.z, {
            x: analysis.grid.xs,
            y: analysis.grid.ys,
            levels: [value],
            colour: tokens.tab1,
            dash: 'dashed',
            width: 2,
            labels: false,
            name: 'level set through p',
          }),
          points([{ name: 'maximum n/N', x: [mx], y: [my], colour: tokens.fg }]),
          ...(len > 1e-9
            ? [
                vectorField([{ from: [px, py], to: [px + (0.14 * tx) / len, py + (0.14 * ty) / len], magnitude: 1 }], {
                  colour: tokens.fg,
                  head: 10,
                  width: 2,
                }),
              ]
            : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { limits: X_RANGE, show: false, splitLine: false },
          y: { limits: Y_RANGE, show: false, splitLine: false },
        },
      )
    },
    [analysis, value, c1, c2, c3, px, py, tx, ty, tokens],
  )

  const buildPartials = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram([1, 2, 3], {
            bins: [0.6, 1.4, 1.6, 2.4, 2.6, 3.4],
            weights: [c1 / p[0], c2 / p[1], c3 / p[2]],
            name: 'nᵢ / pᵢ',
            colour: tokens.tab0,
            opacity: 1,
          }),
          lines([{ name: 'λ = N', x: [0.5, 3.5], y: [total, total], colour: tokens.tab1, dash: 'dashed' }]),
        ],
        {
          figure: fig,
          x: { label: 'category i', limits: [0, 4] },
          y: { label: '∂ℓ/∂pᵢ', limits: [0, 3 * total] },
        },
      ),
    [p, c1, c2, c3, total, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Maximum likelihood on the probability simplex"
      caption="Left: the simplex of three-category distributions, with vertex $i$ the distribution $p_i = 1$ (bottom left $p_1$, bottom right $p_2$, top $p_3$). Grey lines are contours of the log-likelihood $\ell(p) = \sum_i n_i \log p_i$, and the arrow is the part of $\nabla \ell$ that lies along the simplex. Drag $p$, and set the counts with the sliders. Right: the partial derivatives $n_i/p_i$. At the maximum all three equal $\lambda = N$, so $\nabla \ell$ is parallel to the normal $\mathbf{1}$ of the constraint and the arrow vanishes."
      controls={
        <>
          <NumberField label="count n₁" value={state.n1} onChange={(n1) => set({ n1 })} {...COUNT} />
          <NumberField label="count n₂" value={state.n2} onChange={(n2) => set({ n2 })} {...COUNT} />
          <NumberField label="count n₃" value={state.n3} onChange={(n3) => set({ n3 })} {...COUNT} />
        </>
      }
      readouts={[
        { label: 'p', value: `(${p.map((v) => formatNumber(v)).join(', ')})` },
        { label: 'ℓ(p)', value: formatNumber(value) },
        { label: 'maximum n/N', value: `(${mle.map((v) => formatNumber(v)).join(', ')})` },
        { label: 'ℓ(n/N)', value: formatNumber(best) },
        { label: 'λ = mean of nᵢ/pᵢ', value: formatNumber(lambda) },
        { label: '‖∇ℓ − λ1‖', value: formatNumber(residual) },
        { label: 'N', value: total },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          aspect={1.15}
          build={buildSimplex}
          overlay={
            <DraggablePoints
              points={[[px, py]]}
              onChange={(pts) => {
                const q = pts[0]
                if (q) setP(clampToSimplex(toSimplex(q)))
              }}
              colour={tokens.tab2}
              labels={['p']}
            />
          }
        />
        <ResponsiveChart aspect={1.2} build={buildPartials} />
      </div>
    </FigureFrame>
  )
}
