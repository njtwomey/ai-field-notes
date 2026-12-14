import { useCallback, useMemo } from 'react'
import { cartesian, type Curve, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggablePoints, FigureFrame, onGraph, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { logit } from 'omai-engine/numerics/special'
import { item } from 'omai-engine/tensor'
import { grid, tags } from '../_shared/geometry'

type Fn = 'arsinh' | 'artanh' | 'arcosh'
const V = 4

type Spec = {
  label: string
  forward: (x: number) => number
  inverse: (y: number) => number
  /** Domain of the forward function shown, and of the inverse. */
  xs: number[]
  ys: number[]
  /** The logarithmic form of the inverse, drawn dashed over it. */
  closed: (y: number) => number
  closedName: string
  /** A simpler curve the inverse approaches, drawn muted. */
  approx?: { name: string; f: (y: number) => number; ys: number[] }
}

const SPECS: Record<Fn, Spec> = {
  arsinh: {
    label: 'arsinh, inverse of sinh',
    forward: Math.sinh,
    inverse: Math.asinh,
    xs: grid(-2.1, 2.1, 241),
    ys: grid(-V, V, 241),
    closed: (y) => Math.log(y + Math.sqrt(y * y + 1)),
    closedName: 'log(y + √(y² + 1))',
    approx: { name: 'log 2y', f: (y) => Math.log(2 * y), ys: grid(0.05, V, 200) },
  },
  artanh: {
    label: 'artanh, inverse of tanh',
    forward: Math.tanh,
    inverse: Math.atanh,
    xs: grid(-V, V, 241),
    ys: grid(-0.995, 0.995, 241),
    closed: (y) => 0.5 * item(logit((1 + y) / 2)),
    closedName: '½ logit((1 + y)/2)',
  },
  arcosh: {
    label: 'arcosh, inverse of cosh on x ≥ 0',
    forward: Math.cosh,
    inverse: Math.acosh,
    xs: grid(0, 2.1, 241),
    ys: grid(1, V, 241),
    closed: (y) => Math.log(y + Math.sqrt(y * y - 1)),
    closedName: 'log(y + √(y² − 1))',
    approx: { name: 'log 2y', f: (y) => Math.log(2 * y), ys: grid(0.6, V, 200) },
  },
}
const OPTIONS = (Object.keys(SPECS) as Fn[]).map((k) => ({ value: k, label: SPECS[k].label }))

/**
 * An inverse function is its forward function reflected in the line y = x. Drag a point along the forward curve; its
 * mirror image lies on the inverse, which matches its closed logarithmic form.
 */
export function InverseGraphs() {
  const { values, set } = useParams<{ fn: Fn; x0: number }>({ fn: 'arsinh', x0: 1.2 })
  const tokens = useTokens()
  const spec = SPECS[values.fn]
  const lo = spec.xs[0] ?? -2
  const hi = spec.xs[spec.xs.length - 1] ?? 2
  // The handle's range: the old slider's [−2, 2] within the forward function's domain.
  const xLo = Math.max(-2, lo)
  const xHi = Math.min(2, hi)
  const x0 = Math.min(hi, Math.max(lo, values.x0))
  const y0 = spec.forward(x0)

  const curves = useMemo(
    () => ({
      fwd: spec.xs.map(spec.forward),
      inv: spec.ys.map(spec.inverse),
      closed: spec.ys.map(spec.closed),
      approx: spec.approx ? spec.approx.ys.map(spec.approx.f) : [],
    }),
    [spec],
  )

  const build = useCallback(
    (fig: Figure) => {
      const list: Curve[] = [
        { name: 'y = x', x: [-V, V], y: [-V, V], colour: tokens.muted, dash: 'dashed' },
        { name: 'forward function', x: spec.xs, y: curves.fwd, colour: tokens.muted },
      ]
      if (spec.approx)
        list.push({ name: spec.approx.name, x: spec.approx.ys, y: curves.approx, colour: tokens.muted, dash: 'dashed' })
      list.push(
        { name: spec.label.split(',')[0] ?? spec.label, x: spec.ys, y: curves.inv, colour: tokens.tab0, width: 4 },
        { name: spec.closedName, x: spec.ys, y: curves.closed, colour: tokens.fg, dash: 'dashed', width: 1.5 },
        { name: 'reflection', x: [x0, y0], y: [y0, x0], colour: tokens.muted, dash: 'dashed' },
      )
      return cartesian(
        [
          lines(list),
          points([{ name: 'mirror image', x: [y0], y: [x0], colour: tokens.tab0, size: 9 }]),
          tags([[x0, y0]], ['(x, f(x))'], tokens.fg),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x', limits: [-V, V] }, y: { label: 'y', limits: [-V, V] } },
      )
    },
    [spec, curves, x0, y0, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Inverse hyperbolic functions as reflections"
      caption="Pick a function and drag the point along the forward curve (grey). Its reflection in the line $y = x$ (dashed) lies on the inverse function (blue), and the dashed ink curve, the closed logarithmic form, lies exactly on top of it. For arsinh and arcosh the dashed grey curve is $\log 2y$: both grow like a logarithm for large arguments. arsinh is defined for every real number, arcosh only from 1, and artanh only on $(-1, 1)$, where it is half the logit of $(1 + y)/2$."
      controls={<Select label="function" value={values.fn} options={OPTIONS} onChange={(v) => set({ fn: v })} />}
      readouts={[
        { label: 'x', value: formatNumber(x0) },
        { label: 'forward value y', value: formatNumber(y0) },
        { label: 'inverse of y', value: formatNumber(spec.inverse(y0)) },
        { label: 'closed form of y', value: formatNumber(spec.closed(y0)) },
      ]}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[[x0, y0]]}
              labels={['(x, f(x))']}
              colour={tokens.tab1}
              constrain={onGraph(spec.forward, [xLo, xHi])}
              onChange={(pts) => {
                const p = pts[0]
                if (p !== undefined) set({ x0: Math.round(p[0] * 100) / 100 })
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
