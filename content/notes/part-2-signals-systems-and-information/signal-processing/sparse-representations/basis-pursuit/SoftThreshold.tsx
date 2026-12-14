import { useCallback, useMemo } from 'react'
import { proxL1 } from 'omai-engine/optim'
import { linspace, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const R = 3
const XS = toFlat(linspace(-R, R, 601))

/** Soft thresholding of each value at level λ, the proximal operator of λ‖·‖₁. */
const soft = (values: readonly number[], lambda: number) => toFlat(proxL1(values, lambda))

/**
 * The one-coordinate problem min_x ½(x − v)² + λ|x|: a parabola centred on v plus a V. Its minimiser is the soft
 * threshold of v, which is zero while |v| ≤ λ.
 */
export function SoftThreshold() {
  const tk = useTokens()
  const { values, set } = useParams({ v: 1.8, lambda: 0.8 })
  const { v, lambda } = values

  const d = useMemo(() => {
    const quad = XS.map((x) => 0.5 * (x - v) ** 2)
    const pen = XS.map((x) => lambda * Math.abs(x))
    const total = XS.map((_, i) => quad[i] + pen[i])
    const xStar = soft([v], lambda)[0]
    const softMap = soft(XS, lambda)
    // NaN breaks the line at the two jumps.
    const hard = { x: [-R, -lambda, NaN, -lambda, lambda, NaN, lambda, R], y: [-R, -lambda, NaN, 0, 0, NaN, lambda, R] }
    return { quad, pen, total, xStar, fStar: 0.5 * (xStar - v) ** 2 + lambda * Math.abs(xStar), softMap, hard }
  }, [v, lambda])

  const buildObjective = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$\\frac{1}{2}(x - v)^2$', x: XS, y: d.quad, colour: tk.muted, dash: 'dashed' },
            { name: '$\\lambda|x|$', x: XS, y: d.pen, colour: tk.muted, dash: 'dashed' },
            { name: '$\\frac{1}{2}(x - v)^2 + \\lambda|x|$', x: XS, y: d.total, colour: tk.tab0 },
          ]),
          points([{ name: 'minimiser', x: [d.xStar], y: [d.fStar], colour: tk.fg, size: 10 }]),
        ],
        { figure: fig, x: { label: '$x$', limits: [-R, R] }, y: { label: 'objective', limits: [0, 6] } },
      ),
    [d, tk],
  )
  const buildMap = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'identity', x: [-R, R], y: [-R, R], colour: tk.muted, dash: 'dashed' },
            { name: 'soft thresholding $S_\\lambda(v)$', x: XS, y: d.softMap, colour: tk.tab0 },
            { name: 'hard thresholding at $\\lambda$', x: d.hard.x, y: d.hard.y, colour: tk.tab1, dash: 'dashed' },
          ]),
          points([{ name: 'this input', x: [v], y: [d.xStar], colour: tk.fg, size: 10 }]),
        ],
        { figure: fig, x: { label: 'input $v$', limits: [-R, R] }, y: { label: 'output', limits: [-R, R] } },
      ),
    [d, v, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Soft thresholding is the proximal step of the $\ell_1$ penalty"
      caption="Left: the one-coordinate problem $\frac{1}{2}(x - v)^2 + \lambda|x|$ (solid) is a parabola centred on the input $v$ (drag the guide) plus a V of slope $\lambda$ (both dashed). Its minimiser (the dot) is $v$ moved towards zero by $\lambda$, and it is exactly zero while $|v| \le \lambda$, because the V's kink at zero is steeper than the parabola's slope there. Right: the map from $v$ to the minimiser, soft thresholding, beside hard thresholding at the same level, which keeps a large input unchanged and zeroes a small one."
      controls={
        <NumberField
          label="$\lambda$"
          value={lambda}
          onChange={(x) => set({ lambda: x })}
          min={0}
          max={2}
          step={0.02}
        />
      }
      readouts={[
        { label: 'minimiser $S_\\lambda(v)$', value: formatNumber(d.xStar) },
        { label: 'shrinkage $v - S_\\lambda(v)$', value: formatNumber(v - d.xStar) },
        { label: 'zero?', value: Math.abs(v) <= lambda ? 'yes: |v| ≤ λ' : 'no: |v| > λ' },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          aspect={1.2}
          build={buildObjective}
          overlay={
            <DraggableLine
              colour={tk.tab2}
              axis="x"
              value={v}
              onChange={(x) => set({ v: x })}
              min={-R}
              max={R}
              step={0.02}
              label="$v$"
            />
          }
        />
        <ResponsiveChart aspect={1.2} build={buildMap} />
      </div>
    </FigureFrame>
  )
}
