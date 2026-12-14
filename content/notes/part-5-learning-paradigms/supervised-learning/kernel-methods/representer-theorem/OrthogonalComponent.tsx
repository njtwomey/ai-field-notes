import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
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
import { KERNEL_OPTIONS, type KernelName } from '../_shared/kernels'
import { GRID, representerStudy, X_RANGE } from '../_shared/representer'

const Y_RANGE: [number, number] = [-1.5, 2]
const INITIAL: [number, number][] = [
  [0.25, 1],
  [0.75, 0.5],
]
const Z_BOX: [number, number] = [0.02, 1]

/**
 * The representer theorem on a regularised regression: the kernel ridge fit as a sum of weighted kernel bumps, and a
 * function h that is zero at every training input, so adding εh leaves the loss alone and only raises the norm.
 */
export function OrthogonalComponent() {
  const t = useTokens()
  const [pts, setPts] = useState<[number, number][]>(INITIAL)
  const { values, set } = useParams({
    kernel: 'brownian' as KernelName,
    lengthScale: 0.2,
    lambda: 0.25,
    z: 0.5,
    eps: 2,
  })
  const r = useMemo(
    () =>
      representerStudy({
        points: pts,
        kernel: values.kernel,
        lengthScale: values.lengthScale,
        lambda: values.lambda,
        z: values.z,
        eps: values.eps,
      }),
    [pts, values.kernel, values.lengthScale, values.lambda, values.z, values.eps],
  )

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...r.bumps.map((b, i) => ({
              name: i === 0 ? 'αᵢ k(xᵢ, ·)' : `bump ${i + 1}`,
              x: GRID,
              y: b,
              colour: t.muted,
              width: 1,
              dash: 'dashed' as const,
            })),
            { name: 'f + εh', x: GRID, y: r.perturbed, colour: t.tab1, width: 2 },
            { name: 'f = Σ αᵢ k(xᵢ, ·)', x: GRID, y: r.f, colour: t.tab0, width: 2.5 },
          ]),
          points([{ name: 'data', x: r.x, y: r.y, colour: t.fg, size: 8 }]),
        ],
        { figure: fig, legend: false, x: { label: 'x', limits: X_RANGE }, y: { label: 'f(x)', limits: Y_RANGE } },
      ),
    [r, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Adding a component the loss cannot see"
      caption="Kernel ridge regression through the points (ink): the blue curve is the minimiser $f = \sum_i \alpha_i k(x_i, \cdot)$, and the dashed grey curves are its terms $\alpha_i k(x_i, \cdot)$. The orange curve adds $\varepsilon h$, where $h = k(z, \cdot) - \sum_i \beta_i k(x_i, \cdot)$ is the representer of a further point $z$ with its projection onto the span of the training representers removed. The function $h$ is zero at every training input, so the loss is unchanged, while the squared norm grows by $\varepsilon^2 \norm{h}^2$, so the objective $J = \text{loss} + \lambda \norm{f}^2$ rises unless $\varepsilon = 0$. Drag the points and the dashed vertical line at $z$. With $\min(x, x')$ and the starting values, $\alphavec = (2, 0)$, the loss is 0.25, $\norm{f}^2 = 1$ and $J = 0.5$; $h$ is a tent of height 0.125 at $z = 0.5$ with $\norm{h}^2 = 0.125$."
      controls={
        <>
          <Select label="kernel" value={values.kernel} options={KERNEL_OPTIONS} onChange={(v) => set({ kernel: v })} />
          <NumberField
            label="length-scale ℓ"
            value={values.lengthScale}
            onChange={(v) => set({ lengthScale: v })}
            min={0.05}
            max={0.6}
            step={0.01}
          />
          <NumberField
            label="ridge λ"
            value={values.lambda}
            onChange={(v) => set({ lambda: v })}
            min={0.001}
            max={10}
            log
            ladder={[0.01, 0.1, 0.25, 1]}
          />
          <NumberField
            label="point z"
            value={values.z}
            onChange={(v) => set({ z: v })}
            min={Z_BOX[0]}
            max={Z_BOX[1]}
            step={0.01}
          />
          <NumberField
            label="amount ε"
            value={values.eps}
            onChange={(v) => set({ eps: v })}
            min={-6}
            max={6}
            step={0.1}
          />
          <Button variant="outline" size="sm" onClick={() => setPts(INITIAL)}>
            Reset points
          </Button>
        </>
      }
      readouts={[
        { label: 'coefficients α', value: r.alpha.map((a) => formatNumber(Math.abs(a) < 1e-9 ? 0 : a)).join(', ') },
        { label: 'loss of f', value: formatNumber(r.loss) },
        { label: 'loss of f + εh', value: formatNumber(r.perturbedLoss) },
        { label: '‖f‖²', value: formatNumber(r.norm2) },
        { label: '‖h‖²', value: formatNumber(r.h2) },
        { label: '‖f + εh‖²', value: formatNumber(r.perturbedNorm2) },
        { label: 'J(f)', value: formatNumber(r.objective) },
        { label: 'J(f + εh)', value: formatNumber(r.perturbedObjective) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 320}
        narrowAspect={1.3}
        build={build}
        overlay={
          <>
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={values.z}
              onChange={(v) => set({ z: Math.min(Z_BOX[1], Math.max(Z_BOX[0], Math.round(v * 100) / 100)) })}
              min={Z_BOX[0]}
              max={Z_BOX[1]}
              step={0.01}
              label="z"
            />
            <DraggablePoints
              points={pts}
              constrain={inBox([0.02, 1], [-1.4, 1.9])}
              colour={t.tab2}
              labels={pts.map((_, i) => `point ${i + 1}`)}
              onChange={(moved) => setPts(moved.map((p): [number, number] => [p[0], p[1]]))}
            />
          </>
        }
      />
    </FigureFrame>
  )
}
