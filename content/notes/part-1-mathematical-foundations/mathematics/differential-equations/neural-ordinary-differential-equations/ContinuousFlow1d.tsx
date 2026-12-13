import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator } from 'omai-engine/random'
import { normalPdf } from 'omai-engine/numerics/special'
import { trapezoid } from 'omai-engine/numerics/quadrature'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { integrate } from '../_shared/ode'

const H = 0.02
const Z0 = toFlat(linspace(-4, 4, 321))
const BASE = Z0.map((v) => item(normalPdf(v)))
const SAMPLES = (() => {
  const rs = new Generator(3)
  const normal = () => item(rs.normal([]))
  return Float64Array.from({ length: 4000 }, () => normal())
})()
const LO = -5
const HI = 5

/** The largest value shown so far: the density axis only grows, so a change of a field does not rescale it. */
function useHeldTop(peak: number): number {
  const [held, setHeld] = useState(peak)
  if (peak > held) setHeld(peak)
  return Math.max(held, peak)
}

/**
 * A one-dimensional continuous normalising flow ż = f(z) = a·tanh(2z) + c. Each grid point z₀ is integrated together
 * with its log-density, d log p / dt = −f′(z), which is the instantaneous change of variables.
 */
export function ContinuousFlow1d() {
  const tk = useTokens()
  const { values, set } = useParams({ time: 1, a: 1, c: 0 })
  const { time, a, c } = values

  const result = useMemo(() => {
    const f = (z: number) => a * Math.tanh(2 * z) + c
    const df = (z: number) => (2 * a) / Math.cosh(2 * z) ** 2
    const steps = Math.round(time / H)
    const n = Z0.length
    // One RK4 solve (omai-engine) of the grid points with their log-densities, d log p / dt = −f′(z), and the samples.
    const rhs = (_t: number, s: number[]) => s.map((v, i) => (i < n ? f(v) : i < 2 * n ? -df(s[i - n]) : f(v)))
    const start = [...Z0, ...Z0.map((z0) => Math.log(item(normalPdf(z0)))), ...SAMPLES]
    const { xs } = integrate(rhs, start, 0, steps * H, steps, Infinity)
    const end = xs[xs.length - 1]
    const curve = Z0.map((_, i) => [end[i], end[n + i]] as const)
    const pushed = Float64Array.from(end.slice(2 * n))
    // Mass under the ODE-predicted density, by the trapezoid rule on the moved grid.
    const mass = item(
      trapezoid(
        curve.map((p) => Math.exp(p[1])),
        { x: curve.map((p) => p[0]) },
      ),
    )
    return { curve, pushed, mass }
  }, [time, a, c])

  const density = useMemo(
    () => ({ x: result.curve.map((p) => p[0]), y: result.curve.map((p) => Math.exp(p[1])) }),
    [result],
  )
  const top = useHeldTop(Math.max(...BASE, ...density.y.filter(Number.isFinite)))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(result.pushed, {
            name: 'pushed samples (histogram)',
            bins: 60,
            range: [LO, HI],
            density: true,
            colour: tk.muted,
          }),
          lines([
            { name: 'base density $\\mathcal{N}(0, 1)$', x: Z0, y: BASE, colour: tk.tab1, dash: 'dashed' },
            { name: "$p_t$ from $d \\log p/dt = -f'(z)$", x: density.x, y: density.y, colour: tk.tab0 },
          ]),
        ],
        { figure: fig, x: { label: '$z$', limits: [LO, HI] }, y: { label: 'density', limits: [0, top * 1.1] } },
      ),
    [result, density, top, tk],
  )

  return (
    <FigureFrame
      title="Instantaneous change of variables in one dimension"
      width="fill"
      height="auto"
      controls={
        <>
          <NumberField label="time $t$" value={time} onChange={(v) => set({ time: v })} min={0} max={2} step={0.1} />
          <NumberField label="strength $a$" value={a} onChange={(v) => set({ a: v })} min={-1.5} max={1.5} step={0.1} />
          <NumberField label="drift $c$" value={c} onChange={(v) => set({ c: v })} min={-1} max={1} step={0.1} />
        </>
      }
      readouts={[{ label: 'mass under the curve', value: formatNumber(result.mass) }]}
      caption="Samples from $\mathcal{N}(0, 1)$ follow $\dot{z} = a \tanh(2z) + c$. The histogram shows where they end up. The curve is computed without samples: each grid point is moved by the ODE while its log-density falls at rate $f'(z)$. The two agree. With $a > 0$ the field pushes mass away from 0 and splits the density in two; with $a < 0$ it squeezes the density into a spike."
    >
      <ResponsiveChart aspect={2.1} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
