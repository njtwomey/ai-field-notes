import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { eigvals } from 'omai-engine/numerics/linalg'
import { imag, real, toFlat } from 'omai-engine/tensor'
import { varImpulseResponse } from 'omai-engine/timeseries'

const H = 20
const CIRCLE = Array.from({ length: 121 }, (_, i) => (2 * Math.PI * i) / 120)
const HORIZONS = Array.from({ length: H + 1 }, (_, i) => i)
type Shock = '0' | '1'
type Kind = 'raw' | 'orth'
const SHOCKS: { value: Shock; label: string }[] = [
  { value: '0', label: '$y_1$' },
  { value: '1', label: '$y_2$' },
]
const KINDS: { value: Kind; label: string }[] = [
  { value: 'orth', label: 'orthogonalised' },
  { value: 'raw', label: 'unit error' },
]

export function VarImpulse() {
  const tk = useTokens()
  const { values: state, set } = useParams({
    a11: 0.5,
    a12: 0.2,
    a21: 0.3,
    a22: 0.4,
    rho: 0.5,
    shock: '0' as Shock,
    kind: 'orth' as Kind,
  })

  const result = useMemo(() => {
    const A = [
      [state.a11, state.a12],
      [state.a21, state.a22],
    ]
    const j = Number(state.shock)
    // Phi_h = A^h for a VAR(1). The response to shock j is column j of Phi_h, or of Phi_h P when orthogonalised, with P
    // the Cholesky factor of the error covariance [[1, ρ], [ρ, 1]].
    const fit = {
      coefficients: [A],
      nVars: 2,
      sigma: [
        [1, state.rho],
        [state.rho, 1],
      ],
    }
    const irf = varImpulseResponse(fit, H, { orthogonal: state.kind === 'orth' })
    const r1 = irf.map((M) => M[0][j])
    const r2 = irf.map((M) => M[1][j])
    const z = eigvals(A)
    const re = toFlat(real(z))
    const im = toFlat(imag(z))
    const eigs: [number, number][] = [
      [re[0], im[0]],
      [re[1], im[1]],
    ]
    const radius = Math.max(...eigs.map(([x, y]) => Math.hypot(x, y)))
    return { r1, r2, eigs, radius }
  }, [state.a11, state.a12, state.a21, state.a22, state.rho, state.shock, state.kind])

  const stable = result.radius < 1
  const eigText =
    result.eigs[0][1] === 0
      ? `${formatNumber(result.eigs[0][0])}, ${formatNumber(result.eigs[1][0])}`
      : `${formatNumber(result.eigs[0][0])} ± ${formatNumber(Math.abs(result.eigs[0][1]))}i`

  const yRange = useHeldRange(niceRange(padRange(extentOf([...result.r1, ...result.r2]) ?? [-1, 1], 0.04)))
  const buildIrf = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'response of $y_1$', x: HORIZONS, y: result.r1, colour: tk.tab0, width: 2 },
            { name: 'response of $y_2$', x: HORIZONS, y: result.r2, colour: tk.tab1, width: 2 },
          ]),
        ],
        { figure: fig, x: { label: 'horizon $h$', limits: [0, H] }, y: { label: 'response', limits: yRange } },
      ),
    [result, tk, yRange],
  )
  const buildPlane = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'unit circle',
              x: CIRCLE.map(Math.cos),
              y: CIRCLE.map(Math.sin),
              colour: tk.muted,
              width: 1,
              opacity: 0.7,
            },
          ]),
          points([
            {
              name: 'eigenvalues of $A$',
              x: result.eigs.map((p) => p[0]),
              y: result.eigs.map((p) => p[1]),
              colour: tk.fg,
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          // No legend: two rows of it beside a narrow square left a plot of about 100 px; the caption names the marks.
          legend: false,
          aspect: 'equal',
          x: { label: 'real part', limits: [-2.5, 2.5] },
          y: { label: 'imaginary part', limits: [-2.5, 2.5] },
        },
      ),
    [result, tk],
  )

  const coef = (label: string, value: number, onChange: (v: number) => void, min: number, max: number) => (
    <NumberField
      label={label}
      value={value}
      onChange={onChange}
      min={min}
      max={max}
      step={0.05}
      format={(v) => v.toFixed(2)}
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Impulse responses of a two-variable VAR(1)"
      caption="The sliders set the coefficient matrix $A$ of $y_t = A y_{t-1} + u_t$ and the correlation $\rho$ between the two errors (each with variance 1). The left panel shows how $y_1$ and $y_2$ respond over $h$ steps to a one-standard-deviation shock in the chosen equation. The orthogonalised response uses the Cholesky factor of the error covariance, with $y_1$ ordered first, so a shock to $y_1$ also moves $y_2$ at $h = 0$ by $\rho$. The right panel shows the eigenvalues of $A$ (dots) and the unit circle. Inside the unit circle the responses die out; complex eigenvalues make them oscillate; an eigenvalue outside the circle makes them explode."
      controls={
        <>
          {coef('$a_{11}$', state.a11, (v) => set({ a11: v }), -1, 1.2)}
          {coef('$a_{12}$ (effect of $y_2$ on $y_1$)', state.a12, (v) => set({ a12: v }), -1, 1)}
          {coef('$a_{21}$ (effect of $y_1$ on $y_2$)', state.a21, (v) => set({ a21: v }), -1, 1)}
          {coef('$a_{22}$', state.a22, (v) => set({ a22: v }), -1, 1.2)}
          <NumberField
            label="error correlation $\rho$"
            value={state.rho}
            onChange={(v) => set({ rho: v })}
            min={-0.9}
            max={0.9}
            step={0.05}
            format={(v) => v.toFixed(2)}
          />
          <Choice label="shock to" value={state.shock} options={SHOCKS} onChange={(v) => set({ shock: v })} />
          <Choice label="response" value={state.kind} options={KINDS} onChange={(v) => set({ kind: v })} />
        </>
      }
      readouts={[
        { label: 'eigenvalues of $A$', value: eigText },
        { label: 'largest modulus', value: formatNumber(result.radius) },
        { label: 'VAR', value: stable ? 'stable' : 'not stable' },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-[3fr_2fr] md:items-center">
        <ResponsiveChart className="min-w-0" aspect={480 / 280} narrowAspect={1.4} build={buildIrf} />
        <ResponsiveChart className="min-w-0" square build={buildPlane} />
      </div>
    </FigureFrame>
  )
}
