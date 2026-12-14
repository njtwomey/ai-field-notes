import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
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
import { formatNumber, type Tokens } from 'omai-render/theme'
import { covarianceEllipse } from 'omai-engine/numerics/geometry'
import { inv, solve } from 'omai-engine/numerics/linalg'
import { toArray, toFlat } from 'omai-engine/tensor'

type Vec2 = [number, number]
type Sym = [number, number, number] // [[p, q], [q, r]]

const A: Vec2 = [1, 1]
const H_A: Sym = [2, 1.5, 2]
const H_B: Sym = [1, 0, 0.2]
const DIAG_A: Sym = [H_A[0], 0, H_A[2]]
const LEVELS = [0.25, 1]
const LAMBDAS = Array.from({ length: 81 }, (_, i) => 10 ** (-2 + (4 * i) / 80))
const SLOTS = { a: 0, b: 1, full: 2, diag: 3 }

const quad = ([p, q, r]: Sym, c: Vec2, t: Vec2) => {
  const dx = t[0] - c[0]
  const dy = t[1] - c[1]
  return 0.5 * (p * dx * dx + 2 * q * dx * dy + r * dy * dy)
}

/**
 * The level set ½(θ − c)ᵀH(θ − c) = level, as a closed polyline: the engine's covariance ellipse with covariance H⁻¹
 * at √(2 · level) standard deviations.
 */
function ellipse(h: Sym, c: Vec2, level: number): { x: number[]; y: number[] } {
  const [p, q, r] = h
  const { points } = covarianceEllipse(
    c,
    inv([
      [p, q],
      [q, r],
    ]),
    { nStd: Math.sqrt(2 * level), points: 96 },
  )
  const rows = toArray(points) as number[][]
  const closed = [...rows, rows[0] ?? [c[0], c[1]]]
  return { x: closed.map((v) => v[0] ?? 0), y: closed.map((v) => v[1] ?? 0) }
}

/** Minimiser of L_B(θ) + λ/2 (θ − a)ᵀF(θ − a): solve (H_B + λF)θ = H_B b + λF a. */
function ewc(f: Sym, b: Vec2, lambda: number): Vec2 {
  const p = H_B[0] + lambda * f[0]
  const q = H_B[1] + lambda * f[1]
  const r = H_B[2] + lambda * f[2]
  const rhs: Vec2 = [
    H_B[0] * b[0] + H_B[1] * b[1] + lambda * (f[0] * A[0] + f[1] * A[1]),
    H_B[1] * b[0] + H_B[2] * b[1] + lambda * (f[1] * A[0] + f[2] * A[1]),
  ]
  const t = toFlat(
    solve(
      [
        [p, q],
        [q, r],
      ],
      rhs,
    ),
  )
  return [t[0], t[1]]
}

/** Palette slot k of the site's tokens (aifn `slot: k`). */
const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k] ?? t.fg

/** Level sets of one quadratic, joined with NaN breaks into one curve (one legend entry). */
function contourCurve(h: Sym, c: Vec2): { x: number[]; y: number[] } {
  const x: number[] = []
  const y: number[] = []
  LEVELS.forEach((lv, k) => {
    const e = ellipse(h, c, lv)
    if (k > 0) {
      x.push(Number.NaN)
      y.push(Number.NaN)
    }
    x.push(...e.x)
    y.push(...e.y)
  })
  return { x, y }
}

const CONTOURS_A = contourCurve(H_A, A)
const snap = (v: number) => Number((Math.round(v / 0.05) * 0.05).toFixed(2))

/** Two quadratic tasks; EWC with the exact curvature of task A against its diagonal approximation. */
export function EwcFigure() {
  const tokens = useTokens()
  const { values, set } = useParams({ lambda: 1, b1: -1, b2: 0.5 })
  const lambda = values.lambda
  const b: Vec2 = useMemo(() => [values.b1, values.b2], [values.b1, values.b2])

  const paths = useMemo(() => {
    const full = LAMBDAS.map((l) => ewc(H_A, b, l))
    const diag = LAMBDAS.map((l) => ewc(DIAG_A, b, l))
    return { full, diag, contoursB: contourCurve(H_B, b) }
  }, [b])
  const full = ewc(H_A, b, lambda)
  const diag = ewc(DIAG_A, b, lambda)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'task A loss contours', ...CONTOURS_A, colour: slotColour(tokens, SLOTS.a) },
            { name: 'task B loss contours', ...paths.contoursB, colour: slotColour(tokens, SLOTS.b) },
            {
              name: 'EWC path, exact curvature',
              x: paths.full.map((p) => p[0]),
              y: paths.full.map((p) => p[1]),
              colour: slotColour(tokens, SLOTS.full),
              dash: 'dashed',
            },
            {
              name: 'EWC path, diagonal',
              x: paths.diag.map((p) => p[0]),
              y: paths.diag.map((p) => p[1]),
              colour: slotColour(tokens, SLOTS.diag),
              dash: 'dashed',
            },
          ]),
          points([
            { name: 'EWC solution, exact', x: [full[0]], y: [full[1]], colour: slotColour(tokens, SLOTS.full) },
            { name: 'EWC solution, diagonal', x: [diag[0]], y: [diag[1]], colour: slotColour(tokens, SLOTS.diag) },
            { name: 'task optima', x: [A[0], b[0]], y: [A[1], b[1]], colour: tokens.fg },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$\\theta_1$', limits: [-3, 3] },
          y: { label: '$\\theta_2$', limits: [-3, 3] },
        },
      ),
    [paths, full, diag, b, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Elastic weight consolidation on two quadratic tasks"
      caption="Task A has its minimum at (1, 1) with correlated curvature; task B's minimum, the red point, can be dragged. Training on B alone would move the weights to B's minimum and raise A's loss. EWC adds the penalty $\frac{\lambda}{2} (\theta - \theta_A)^\top F (\theta - \theta_A)$. With the exact curvature of A (the Laplace approximation, exact for a quadratic) and $\lambda = 1$, the solution is the joint minimiser of both losses. The diagonal approximation ignores the correlation between the two weights, so at $\lambda = 1$ it misses the joint minimiser: with the initial optima the summed loss is 1.40 against 1.08. Large $\lambda$ pins the weights to $\theta_A$; small $\lambda$ lets them go to B's minimum."
      controls={
        <>
          <NumberField
            label="penalty strength $\lambda$"
            value={lambda}
            onChange={(v) => set({ lambda: v })}
            min={0.01}
            max={100}
            log
          />
          <NumberField
            label="task B optimum, $\theta_1$"
            value={values.b1}
            onChange={(v) => set({ b1: v })}
            min={-2.5}
            max={2.5}
            step={0.05}
          />
          <NumberField
            label="task B optimum, $\theta_2$"
            value={values.b2}
            onChange={(v) => set({ b2: v })}
            min={-2.5}
            max={2.5}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'exact: $L_A$', value: formatNumber(quad(H_A, A, full)) },
        { label: '$L_B$', value: formatNumber(quad(H_B, b, full)) },
        { label: 'diagonal: $L_A$', value: formatNumber(quad(H_A, A, diag)) },
        { label: '$L_B$', value: formatNumber(quad(H_B, b, diag)) },
      ]}
    >
      <div className="mx-auto w-full max-w-[460px]">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[b]}
              labels={['task B optimum']}
              colour={tokens.tab7}
              constrain={chain(onGrid(0.05), inBox([-2.5, 2.5], [-2.5, 2.5]))}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ b1: snap(p[0]), b2: snap(p[1]) })
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
