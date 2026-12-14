import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { dirichlet, grid1d, heat1d } from 'omai-engine/dynamics/pde'
import { erf } from 'omai-engine/numerics/special'
import { item, linspace, toArray, toFlat } from 'omai-engine/tensor'

const DX = 0.05
const X = toFlat(linspace(-3, 3, Math.round(6 / DX) + 1))
const HALF = 0.25
const U0 = X.map((x): number => (Math.abs(x) < HALF ? 1 : 0))
const FINE = toFlat(linspace(-3, 3, 601))

/** Exact solution for a box of half-width a on the whole line (D = 1): the box convolved with a Gaussian. */
const exact = (x: number, t: number) =>
  t <= 0
    ? Math.abs(x) < HALF
      ? 1
      : 0
    : 0.5 * (item(erf((x + HALF) / Math.sqrt(4 * t))) - item(erf((x - HALF) / Math.sqrt(4 * t))))

/** Explicit finite differences for u_t = u_xx: uⱼ ← uⱼ + r(uⱼ₊₁ − 2uⱼ + uⱼ₋₁), with the ends held at 0 (omai-engine's heat1d). */
export function FiniteDifference() {
  const tk = useTokens()
  const { values, set } = useParams({ r: 0.4, steps: 40 })

  const { u, t } = useMemo(() => {
    const dt = values.r * DX * DX
    if (values.steps === 0) return { u: U0, t: 0 }
    // omai-engine's FTCS scheme with the ends held at 0.
    const sol = heat1d(U0, grid1d(X[0], X[X.length - 1], X.length), {
      dt,
      tEnd: values.steps * dt,
      scheme: 'explicit',
      left: dirichlet(),
      right: dirichlet(),
    })
    const rows = toArray(sol.u) as number[][]
    return { u: rows[rows.length - 1], t: values.steps * dt }
  }, [values.r, values.steps])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'exact', x: FINE, y: FINE.map((x) => exact(x, t)), colour: tk.fg, dash: 'dashed' },
            { name: 'finite differences', x: X, y: u, colour: tk.tab0 },
          ]),
          points([{ name: 'grid values', x: X, y: u, colour: tk.tab0, size: 4 }]),
        ],
        { figure: fig, x: { label: 'x', limits: [-1.5, 1.5] }, y: { label: 'u', limits: [-0.6, 1.4] } },
      ),
    [u, t, tk],
  )
  const maxAbs = Math.max(...u.map(Math.abs))

  return (
    <FigureFrame
      title="The explicit scheme and its stability limit"
      width="fill"
      height="auto"
      controls={
        <>
          <NumberField
            label="r = D Δt / Δx²"
            value={values.r}
            onChange={(v) => set({ r: v })}
            min={0.1}
            max={0.7}
            step={0.02}
          />
          <NumberField
            label="time steps n"
            value={values.steps}
            onChange={(v) => set({ steps: v })}
            min={0}
            max={200}
            integer
          />
        </>
      }
      readouts={[
        { label: 'time t = n r Δx²', value: formatNumber(t) },
        { label: 'max |u|', value: maxAbs > 1e4 ? maxAbs.toExponential(1) : formatNumber(maxAbs) },
        { label: 'saw-tooth multiplier 1 − 4r', value: formatNumber(1 - 4 * values.r) },
      ]}
      caption="A box of heat evolved by the explicit finite-difference scheme on a grid with $\Delta x = 0.05$, against the exact solution (dashed). The ratio $r = D \Delta t / \Delta x^2$ sets the time step. For $r \le \tfrac12$ each new value is an average of three old values with non-negative weights, and the scheme is stable. Push $r$ above $\tfrac12$ and step forward: a saw-tooth pattern on the grid scale grows until it swamps the solution."
    >
      <ResponsiveChart aspect={2.1} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
