import { useCallback, useMemo } from 'react'
import {
  BACKWARD_EULER,
  DORMAND_PRINCE,
  EULER,
  HEUN,
  RK4,
  type RungeKuttaCoefficients,
  stabilityFunction,
  stabilityRegion,
  TRAPEZOID,
} from 'omai-engine/dynamics/ode'
import { cartesian, contours, heatmap } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import palette from '@design/palette.json'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  ResponsiveChart,
  useColourMode,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { bdfAmplification, bdfRegion, type BdfMethod } from '../_shared/multistep-stability'

const fmt = (v: number) => formatNumber(v)

const STABILITY_LEVELS = [0]
const STABILITY_METHODS = [
  { value: 'euler', label: 'explicit Euler' },
  { value: 'heun', label: 'Heun (order 2)' },
  { value: 'rk4', label: 'RK4 (order 4)' },
  { value: 'dormand-prince', label: 'Dormand–Prince (order 5)' },
  { value: 'implicit-euler', label: 'implicit Euler (A-stable)' },
  { value: 'implicit-trapezoid', label: 'implicit trapezoid (A-stable)' },
  { value: 'bdf2', label: 'BDF2 (A-stable)' },
  { value: 'bdf3', label: 'BDF3 (stiff-stable)' },
] as const

type Method = (typeof STABILITY_METHODS)[number]['value']
// The one-step methods as Runge–Kutta coefficients; the BDF methods by the roots of their characteristic polynomial.
const RUNGE_KUTTA: Partial<Record<Method, RungeKuttaCoefficients>> = {
  euler: EULER,
  heun: HEUN,
  rk4: RK4,
  'dormand-prince': DORMAND_PRINCE,
  'implicit-euler': BACKWARD_EULER,
  'implicit-trapezoid': TRAPEZOID,
}
const REAL: [number, number] = [-6, 3]
const IMAG: [number, number] = [-4.5, 4.5]
const N = 91
const clip = (v: number) => Math.max(-1.5, Math.min(1.5, Math.log10(v)))

function amplificationAt(method: Method, re: number, im: number): number {
  const rk = RUNGE_KUTTA[method]
  if (rk === undefined) return bdfAmplification(method as BdfMethod, re, im)
  const r = stabilityFunction(rk, { re, im })
  return Math.hypot(r.re, r.im)
}

export function StabilityRegion() {
  const tk = useTokens()
  const mode = useColourMode()
  const { values, set } = useParams({ method: 'rk4' as Method, zr: -2, zi: 1.5 })
  const { method } = values
  const z: [number, number] = [values.zr, values.zi]

  const grid = useMemo(() => {
    const rk = RUNGE_KUTTA[method]
    if (rk !== undefined) {
      const region = stabilityRegion(rk, { re: REAL, im: IMAG, n: N })
      return { x: [...region.re], y: [...region.im], z: region.modulus.map((r) => r.map(clip)) }
    }
    const x = Array.from({ length: N }, (_, k) => REAL[0] + ((REAL[1] - REAL[0]) * k) / (N - 1))
    const y = Array.from({ length: N }, (_, k) => IMAG[0] + ((IMAG[1] - IMAG[0]) * k) / (N - 1))
    return { x, y, z: bdfRegion(method as BdfMethod, x, y).map((r) => r.map(clip)) }
  }, [method])

  // palette.json's diverging ramp: blue below the midpoint (|R| < 1, stable), red above.
  const ramp = useMemo(
    () => [...palette.diverging.negative, palette.diverging.midpoint[mode], ...palette.diverging.positive],
    [mode],
  )
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(grid.z, { x: grid.x, y: grid.y, ramp, range: [-1.5, 1.5], label: 'log₁₀ amplification' }),
          contours(grid.z, { x: grid.x, y: grid.y, levels: STABILITY_LEVELS, colour: tk.fg, labels: false }),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'Re z = Re(hλ)', limits: REAL },
          y: { label: 'Im z = Im(hλ)', limits: IMAG },
        },
      ),
    [grid, ramp, tk],
  )

  const a = amplificationAt(method, z[0], z[1])

  return (
    <FigureFrame
      title="Linear stability regions in the complex plane"
      purpose="A solver applied to ẋ = λx is stable when z = hλ lies where amplification |R(z)| ≤ 1 (blue). Explicit methods have bounded regions; A-stable implicit methods encompass the entire left half-plane Re(z) ≤ 0."
      width="fill"
      height="auto"
      controls={
        <Select
          width="auto"
          label="solver"
          value={method}
          options={STABILITY_METHODS.map((m) => ({ value: m.value, label: m.label }))}
          onChange={(v) => set({ method: v })}
        />
      }
      readouts={[
        { label: 'z = hλ', value: `${fmt(z[0])} ${z[1] < 0 ? '−' : '+'} ${fmt(Math.abs(z[1]))}i` },
        { label: 'amplification |R(z)|', value: fmt(a) },
        { label: 'linearly stable', value: a <= 1 + 1e-12 ? 'yes' : 'no' },
      ]}
      caption="Colour: $\log_{10}$ of the amplification factor $|R(z)|$, clipped to $\pm 1.5$. The blue region ($|R| \le 1$) is stable; in the red region ($|R| > 1$) errors grow exponentially. The contour is the stability boundary $|R| = 1$. Drag the point $z$ to probe the response. Implicit Euler and the implicit trapezoid rule cover the entire left half-plane (A-stability), which allows arbitrarily large steps on stiff decaying modes."
    >
      <ResponsiveChart
        aspect={1.25}
        narrowAspect={1}
        build={build}
        overlay={
          <DraggablePoints
            points={[z]}
            onChange={(next) => {
              const p = next[0]
              if (p !== undefined) set({ zr: p[0], zi: p[1] })
            }}
            constrain={inBox(REAL, IMAG)}
            colour="var(--wb-fg, #0a0a0a)"
            labels={['z']}
          />
        }
      />
    </FigureFrame>
  )
}
