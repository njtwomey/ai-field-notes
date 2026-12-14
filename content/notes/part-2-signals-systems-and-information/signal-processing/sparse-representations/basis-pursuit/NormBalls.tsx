import { useCallback, useMemo } from 'react'
import { basisPursuit } from 'omai-engine/optim'
import { linspace, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  onGrid,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const R = 3
const THETA = toFlat(linspace(0, 2 * Math.PI, 241))
/** Entries this close to zero count as zero in the readouts. */
const ZERO = 1e-6

/** The ℓ2 solution stays in [−2.5, 2.5]² on a grid of 0.05, as its two coordinates did. */
const KEEP_P = chain(onGrid(0.05), inBox([-2.5, 2.5], [-2.5, 2.5]))
const nonZeros = (x: readonly number[]) => x.filter((v) => Math.abs(v) > ZERO).length
const show = (x: readonly number[]) => `(${x.map((v) => formatNumber(Math.abs(v) < ZERO ? 0 : v)).join(', ')})`

/**
 * The solutions of one equation a·x = b in two unknowns form a line. The smallest ℓ2 ball touches it at the foot of the
 * perpendicular from the origin, which is dense; the smallest ℓ1 ball, a diamond, touches it at a corner on an axis.
 */
export function NormBalls() {
  const tk = useTokens()
  const { values, set } = useParams({ px: 1.4, py: 0.6, half: false as boolean })
  const { px, py, half } = values

  const g = useMemo(() => {
    // The line is {x : p·x = |p|²}, perpendicular to p through p, so p is its point of least ℓ2 norm.
    // At the origin the line is undefined, so a handle dragged there is held a little to its right.
    const p = Math.hypot(px, py) < 0.05 ? [0.05, 0] : [px, py]
    const norm = Math.hypot(p[0], p[1])
    const [ux, uy] = [p[0] / norm, p[1] / norm]
    const b = norm * norm
    const t = [-4 * R, 4 * R]
    const line = { x: t.map((s) => p[0] - s * uy), y: t.map((s) => p[1] + s * ux) }
    // ADMM converges slowly only near a tie, where the readouts report an edge; the cap keeps a drag cheap there.
    const l1 = toFlat(basisPursuit([[p[0], p[1]]], [b], { maxIterations: 2000 }).coef)
    // Every ball is drawn at the size at which it first meets the line.
    const r1 = b / Math.max(Math.abs(p[0]), Math.abs(p[1]))
    const circle = { x: THETA.map((s) => norm * Math.cos(s)), y: THETA.map((s) => norm * Math.sin(s)) }
    const diamond = { x: [r1, 0, -r1, 0, r1], y: [0, r1, 0, -r1, 0] }
    // |x₁|^½ + |x₂|^½ = r^½ is traced by |x₁| = r cos⁴θ, |x₂| = r sin⁴θ; it meets the line at the same corner.
    const quarter = {
      x: THETA.map((s) => r1 * Math.sign(Math.cos(s)) * Math.cos(s) ** 4),
      y: THETA.map((s) => r1 * Math.sign(Math.sin(s)) * Math.sin(s) ** 4),
    }
    const tie = Math.abs(Math.abs(p[0]) - Math.abs(p[1])) < 0.02 * norm
    return { p, line, l1: [l1[0], l1[1]], circle, diamond, quarter, tie }
  }, [px, py])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'solutions of $a^\\top x = b$', x: g.line.x, y: g.line.y, colour: tk.fg },
            { name: 'smallest $\\ell_2$ ball', x: g.circle.x, y: g.circle.y, colour: tk.tab0, dash: 'dashed' },
            { name: 'smallest $\\ell_1$ ball', x: g.diamond.x, y: g.diamond.y, colour: tk.tab1 },
            ...(half
              ? [
                  {
                    name: 'smallest $\\ell_{1/2}$ ball',
                    x: g.quarter.x,
                    y: g.quarter.y,
                    colour: tk.tab2,
                    dash: 'dashed' as const,
                  },
                ]
              : []),
          ]),
          points([{ name: '$\\ell_1$ solution', x: [g.l1[0]], y: [g.l1[1]], colour: tk.tab1, size: 10 }]),
          points([
            {
              x: [px],
              y: [py],
              labels: ['$\\ell_2$ solution'],
              symbol: 'none',
              labelOffset: [6, -12],
              labelColour: tk.fg,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-R, R] },
          y: { label: '$x_2$', limits: [-R, R] },
        },
      ),
    [g, half, px, py, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Why the $\ell_1$ ball finds a sparse solution"
      caption="One equation in two unknowns: every point of the line solves it. The $\ell_2$ solution (the handle; drag it) is the foot of the perpendicular from the origin, where the smallest circle meets the line; both of its coordinates are non-zero. The smallest $\ell_1$ ball, a diamond, first meets the line at one of its corners, which lie on the axes, so the $\ell_1$ solution has one non-zero coordinate. The corner it meets is on the axis of the larger coordinate of the $\ell_2$ solution. When the two coordinates have equal size the line is parallel to an edge of the diamond and every point of that edge is an $\ell_1$ solution. The $\ell_{1/2}$ ball is pointier still and meets the line at the same corner."
      controls={<Toggle label="show the $\ell_{1/2}$ ball" value={half} onChange={(v) => set({ half: v })} />}
      readouts={[
        { label: '$\\ell_2$ solution', value: show(g.p) },
        { label: 'its non-zeros', value: String(nonZeros(g.p)) },
        { label: '$\\ell_1$ solution', value: g.tie ? 'an edge (not unique)' : show(g.l1) },
        { label: 'its non-zeros', value: g.tie ? '1 or 2' : String(nonZeros(g.l1)) },
        {
          label: '$\\|x\\|_1$ of each',
          value: `${formatNumber(Math.abs(g.p[0]) + Math.abs(g.p[1]))} vs ${formatNumber(Math.abs(g.l1[0]) + Math.abs(g.l1[1]))}`,
        },
      ]}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[[px, py]]}
              labels={['$\\ell_2$ solution']}
              colour={tk.tab3}
              constrain={KEEP_P}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ px: p[0], py: p[1] })
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
