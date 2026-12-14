import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Button } from '@/components/ui/button'
import { solveKernelRidge } from 'omai-engine/kernel-methods'
import { crossGram, gram } from 'omai-engine/kernels'
import { linspace, matmul, toFlat } from 'omai-engine/tensor'
import { KERNEL_OPTIONS, kernelByName, type KernelName, rows } from '../_shared/kernels'

const GRID = toFlat(linspace(0, 1, 201))
const GRID_ROWS = rows(GRID)
const X_RANGE: [number, number] = [0, 1]
const Y_RANGE: [number, number] = [-2, 2]
const INITIAL: [number, number][] = [
  [0.2, 0.8],
  [0.45, -0.4],
  [0.6, 0.3],
  [0.85, 1.1],
]

/** The smallest-norm function in an RKHS through the draggable points, f = Σ αᵢ k(xᵢ, ·) with α = K⁻¹y. */
export function MinNormInterpolant() {
  const t = useTokens()
  const [pts, setPts] = useState<[number, number][]>(INITIAL)
  const { values, set } = useParams({ name: 'brownian' as KernelName, ell: 0.2 })

  const r = useMemo(() => {
    const k = kernelByName(values.name, values.ell)
    const X = rows(pts.map((p) => p[0]))
    const y = pts.map((p) => p[1])
    // A tiny ridge keeps K invertible when two points are dragged onto the same x.
    const alpha = toFlat(solveKernelRidge(gram(k, X), y, 1e-9))
    const f = toFlat(matmul(crossGram(k, GRID_ROWS, X), alpha))
    const norm = Math.sqrt(
      Math.max(
        y.reduce((s, v, i) => s + v * alpha[i], 0),
        0,
      ),
    )
    return { f, norm, alpha }
  }, [pts, values.name, values.ell])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'minimum-norm interpolant', x: GRID, y: r.f, colour: t.tab0, width: 2 }]),
          points([{ name: 'points', x: pts.map((p) => p[0]), y: pts.map((p) => p[1]), colour: t.tab1 }]),
        ],
        { figure: fig, x: { label: 'x', limits: X_RANGE }, y: { label: 'f(x)', limits: Y_RANGE } },
      ),
    [r.f, pts, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The smallest function through the points"
      caption="Drag the points. The curve is the function of smallest RKHS norm that passes through all of them, $f = \sum_i \alpha_i k(x_i, \cdot)$ with $\alphavec = \Kmat^{-1} \yvec$, and the readout is its norm $\sqrt{\yvec^\top \Kmat^{-1} \yvec}$. With $k = \min(x, x')$ the norm is the square root of $\int f'(x)^2 \, dx$, so the interpolant is piecewise linear, starts at $f(0) = 0$ and stays flat after the last point. The exponential kernel's norm also charges for $f$ itself, so the curve decays between and beyond the points. The Gaussian kernel gives smooth curves that swing wildly when two nearby points disagree, and the norm grows accordingly."
      controls={
        <>
          <Select label="kernel" value={values.name} options={KERNEL_OPTIONS} onChange={(v) => set({ name: v })} />
          <NumberField
            label="length-scale ℓ"
            value={values.ell}
            onChange={(v) => set({ ell: v })}
            min={0.05}
            max={0.6}
            step={0.01}
          />
          <Button variant="outline" size="sm" onClick={() => setPts(INITIAL)}>
            Reset points
          </Button>
        </>
      }
      readouts={[
        { label: '‖f‖ in the RKHS', value: formatNumber(r.norm) },
        { label: 'coefficients α', value: r.alpha.map((a) => formatNumber(a)).join(', ') },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 360}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggablePoints
            points={pts}
            constrain={inBox([0.01, 1], [-1.9, 1.9])}
            colour={t.tab1}
            labels={pts.map((_, i) => `point ${i + 1}`)}
            onChange={(moved) => setPts(moved.map((p): [number, number] => [p[0], p[1]]))}
          />
        }
      />
    </FigureFrame>
  )
}
