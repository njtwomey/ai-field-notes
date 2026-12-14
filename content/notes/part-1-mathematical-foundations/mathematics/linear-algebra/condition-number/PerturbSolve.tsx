import { useCallback, useMemo, useState } from 'react'
import { solve, svdvals } from 'omai-engine/numerics/linalg'
import { linspace, toFlat } from 'omai-engine/tensor'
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
import { formatNumber } from 'omai-render/theme'

type Vec = [number, number]
const RB = 3
const RX = 4
const keepB = chain(onGrid(0.05), inBox([-RB, RB], [-RB, RB]))
const clamp = (v: number, r: number) => Math.round(Math.min(Math.max(v, -r), r) * 20) / 20

/**
 * Solve A x = b for A with rows (1, 0) and (cos φ, sin φ): two lines meeting at angle φ. A circle of perturbations
 * around b maps through A⁻¹ to an ellipse around x, long when the lines are nearly parallel.
 */
export function PerturbSolve() {
  const { values: state, set } = useParams({ angle: 20, radius: 0.2 })
  const [b, setB] = useState<Vec>([1, 1.2])
  const tk = useTokens()

  const r = useMemo(() => {
    const phi = (state.angle * Math.PI) / 180
    const [c, s] = [Math.cos(phi), Math.sin(phi)]
    const A = [
      [1, 0],
      [c, s],
    ]
    const solveA = (v: Vec): Vec => toFlat(solve(A, v)) as Vec
    const x = solveA(b)
    const ts = toFlat(linspace(0, 2 * Math.PI, 121))
    const circle = ts.map((t): Vec => [b[0] + state.radius * Math.cos(t), b[1] + state.radius * Math.sin(t)])
    const ellipse = circle.map(solveA)
    const [s1, s2] = toFlat(svdvals(A))
    const kappa = s1 / s2
    const far = 4 * RX
    return { x, kappa, sMin: s2, circle, ellipse, far, A: [c, s] }
  }, [state.angle, state.radius, b])

  const [c, s] = r.A
  // Dragging the solution sets b = A x, so the two charts stay consistent.

  const buildB = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'b + δb, ‖δb‖ = r',
              x: r.circle.map((p) => p[0]),
              y: r.circle.map((p) => p[1]),
              colour: tk.tab1,
            },
          ]),
          points([{ name: 'b', x: [b[0]], y: [b[1]], colour: tk.tab1, labels: ['b'], labelOffset: [6, -10] }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: true,
          x: { label: 'b₁', limits: [-RB, RB] },
          y: { label: 'b₂', limits: [-RB, RB] },
        },
      ),
    [r, b, tk],
  )
  const buildX = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'equation 1: x₁ = b₁', x: [b[0], b[0]], y: [-r.far, r.far], colour: tk.tab0, dash: 'dashed' },
            {
              name: 'equation 2: cos φ x₁ + sin φ x₂ = b₂',
              x: [-r.far, r.far],
              y: [(b[1] + c * r.far) / s, (b[1] - c * r.far) / s],
              colour: tk.tab2,
              dash: 'dashed',
            },
            {
              name: 'solutions for b + δb',
              x: r.ellipse.map((p) => p[0]),
              y: r.ellipse.map((p) => p[1]),
              colour: tk.tab1,
            },
          ]),
          points([
            { name: 'x', x: [r.x[0]], y: [r.x[1]], colour: tk.fg, size: 10, labels: ['x'], labelOffset: [6, -10] },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x₁', limits: [-RX, RX] },
          y: { label: 'x₂', limits: [-RX, RX] },
        },
      ),
    [r, b, c, s, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Nearly parallel equations amplify errors"
      controls={
        <>
          <NumberField
            label="angle φ between the equations (degrees)"
            value={state.angle}
            onChange={(angle) => set({ angle })}
            min={3}
            max={90}
            step={1}
          />
          <NumberField
            label="perturbation size r"
            value={state.radius}
            onChange={(radius) => set({ radius })}
            min={0.05}
            max={0.5}
            step={0.05}
          />
        </>
      }
      caption="Each equation of the $2 \times 2$ system $Ax = b$ is a dashed line on the right, and the solution $x$ is where they cross. The circle on the left holds every right-hand side within distance $r$ of $b$. On the right, the same circle solved through $A^{-1}$ becomes an ellipse. Shrink the angle $\varphi$ between the lines: the ellipse stretches along the lines and the condition number grows. Drag $b$ on the left or $x$ on the right."
      readouts={[
        { label: 'κ₂(A) = σ₁/σ₂', value: formatNumber(r.kappa) },
        { label: 'largest ‖δx‖ = r/σ₂', value: formatNumber(state.radius / r.sMin) },
        { label: 'x', value: `(${formatNumber(r.x[0])}, ${formatNumber(r.x[1])})` },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          square
          build={buildB}
          overlay={
            <DraggablePoints
              points={[b]}
              onChange={([p]) => setB([p[0], p[1]])}
              constrain={keepB}
              colour={tk.tab1}
              labels={['b']}
            />
          }
        />
        <ResponsiveChart
          square
          build={buildX}
          overlay={
            <DraggablePoints
              points={[r.x]}
              onChange={([[p, q]]) => setB([clamp(p, RB), clamp(c * p + s * q, RB)])}
              colour={tk.tab3}
              labels={['x']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
