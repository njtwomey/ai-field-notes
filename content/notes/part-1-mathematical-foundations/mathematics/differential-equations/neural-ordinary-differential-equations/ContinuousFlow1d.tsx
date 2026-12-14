import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, useParams, usePlayback, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator } from 'omai-engine/random'
import { normalPdf } from 'omai-engine/numerics/special'
import { trapezoid } from 'omai-engine/numerics/quadrature'
import { item, linspace, toFlat } from 'omai-engine/tensor'
import { integrate } from '../_shared/ode'

const H = 0.02
// The player runs t from 0 to T_END in steps of H, one frame per step.
const T_END = 2
const STEPS = Math.round(T_END / H)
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
  const { values, set } = useParams({ a: 1, c: 0 })
  const { a, c } = values

  // The whole flow from t = 0 to T_END, one state per frame: grid points, their log-densities, then the samples.
  const states = useMemo(() => {
    const f = (z: number) => a * Math.tanh(2 * z) + c
    const df = (z: number) => (2 * a) / Math.cosh(2 * z) ** 2
    const n = Z0.length
    // One RK4 solve (omai-engine) of the grid points with their log-densities, d log p / dt = −f′(z), and the samples.
    const rhs = (_t: number, s: number[]) => s.map((v, i) => (i < n ? f(v) : i < 2 * n ? -df(s[i - n]) : f(v)))
    const start = [...Z0, ...Z0.map((z0) => Math.log(item(normalPdf(z0)))), ...SAMPLES]
    return integrate(rhs, start, 0, STEPS * H, STEPS, Infinity).xs
  }, [a, c])
  const playback = usePlayback(states.length, { fps: 60 })
  const { pause, seek } = playback
  // A new field opens at t = 0.
  useEffect(() => {
    pause()
    seek(0)
  }, [states, pause, seek])
  const frame = Math.min(playback.frame, states.length - 1)

  const result = useMemo(() => {
    const n = Z0.length
    const end = states[frame]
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
  }, [states, frame])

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
      playback={playback}
      controls={
        <>
          <NumberField label="strength $a$" value={a} onChange={(v) => set({ a: v })} min={-1.5} max={1.5} step={0.1} />
          <NumberField label="drift $c$" value={c} onChange={(v) => set({ c: v })} min={-1} max={1} step={0.1} />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `$t$ = ${formatNumber(f * H)}`} />
          </div>
        </>
      }
      readouts={[{ label: 'mass under the curve', value: formatNumber(result.mass) }]}
      caption="Samples from $\mathcal{N}(0, 1)$ follow $\dot{z} = a \tanh(2z) + c$. Play to run $t$ from 0 to 2; the histogram shows where the samples are at time $t$. The curve is computed without samples: each grid point is moved by the ODE while its log-density falls at rate $f'(z)$. The two agree at every $t$. With $a > 0$ the field pushes mass away from 0 and splits the density in two; with $a < 0$ it squeezes the density into a spike."
    >
      <ResponsiveChart aspect={2.1} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
