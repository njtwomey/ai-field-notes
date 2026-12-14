import { useCallback, useMemo, useState } from 'react'
import type { Point2 } from 'omai-engine/numerics/geometry'
import { norm } from 'omai-engine/numerics/linalg'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { cartesian, type Curve, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  onGrid,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const R = 2.2
const keep = chain(onGrid(0.05), inBox([-R, R], [-R, R]))

/** The ℓp norm of a point (omai-engine). */
const pNorm = (v: Point2, p: number) => item(norm(v, p))

/** The sphere of radius r in the ℓp norm, traced by scaling each direction until its norm is r. */
function sphere(p: number, r: number): { x: number[]; y: number[] } {
  const ts = toFlat(linspace(0, 2 * Math.PI, 721))
  const dirs = ts.map((t): Point2 => [Math.cos(t), Math.sin(t)])
  const norms = toFlat(norm(dirs, p, 1))
  const pts = dirs.map((d, i): Point2 => [(r / norms[i]) * d[0], (r / norms[i]) * d[1]])
  return { x: pts.map((q) => q[0]), y: pts.map((q) => q[1]) }
}

/** Unit balls of the ℓp norms, and the ℓp sphere through a draggable point. */
export function UnitBalls() {
  const { values: s, set } = useParams({ p: 1.5, infinite: false as boolean })
  const [x, setX] = useState<Point2>([1.2, 0.6])
  const t = useTokens()
  const pv = s.infinite ? Infinity : s.p

  // The ℓ1, ℓ2 and ℓ∞ unit spheres as a faint reference, drawn once.
  const references = useMemo(
    (): Curve[] => [1, 2, Infinity].map((q) => ({ ...sphere(q, 1), colour: t.muted, width: 1 })),
    [t],
  )

  const r = useMemo(() => {
    const size = pNorm(x, pv)
    const curves: Curve[] = [
      { name: `unit ball, p = ${s.infinite ? '∞' : formatNumber(pv)}`, ...sphere(pv, 1), colour: t.tab0 },
      { name: 'ℓp sphere through x', ...sphere(pv, size), colour: t.tab1, dash: 'dashed' },
    ]
    return { norm: size, curves }
  }, [x, pv, s.infinite, t])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(references),
          lines(r.curves),
          points([{ name: 'x', x: [x[0]], y: [x[1]], colour: t.tab1, labels: ['x'], labelOffset: [6, -10] }]),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁', limits: [-R, R] }, y: { label: 'x₂', limits: [-R, R] } },
      ),
    [references, r, x, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The shape of the unit ball"
      controls={
        <>
          <NumberField
            label="p"
            value={s.p}
            onChange={(p) => set({ p })}
            min={0.5}
            max={8}
            step={0.1}
            disabled={s.infinite}
          />
          <Toggle label="p = ∞" value={s.infinite} onChange={(infinite) => set({ infinite })} />
        </>
      }
      caption="The solid curve is the unit sphere of the $\ell_p$ norm, the points with $\|x\|_p = 1$; the faint curves are the $\ell_1$ diamond, the $\ell_2$ circle and the $\ell_\infty$ square. Raise $p$ and the ball swells from the diamond towards the square. Below $p = 1$ the ball caves in and stops being convex: the formula is no longer a norm. Drag $x$; the dashed curve is the $\ell_p$ sphere through it, and its size is $\|x\|_p$."
      readouts={[
        { label: '‖x‖ₚ', value: formatNumber(r.norm) },
        { label: '‖x‖₁', value: formatNumber(pNorm(x, 1)) },
        { label: '‖x‖₂', value: formatNumber(pNorm(x, 2)) },
        { label: '‖x‖∞', value: formatNumber(pNorm(x, Infinity)) },
        { label: 'convex ball', value: pv >= 1 ? 'yes' : 'no' },
      ]}
    >
      {/* Equal-aspect charts take their height from their width; keep square plots a readable size. */}
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints points={[x]} onChange={([p]) => setX(p)} constrain={keep} colour={t.tab1} labels={['x']} />
          }
        />
      </div>
    </FigureFrame>
  )
}
