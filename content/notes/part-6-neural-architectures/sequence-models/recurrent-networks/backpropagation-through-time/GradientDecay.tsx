import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, useHeldRange } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { eigvals, norm } from 'omai-engine/numerics/linalg'
import { Generator } from 'omai-engine/random'
import {
  add,
  div,
  item,
  matmul,
  mul,
  reshape,
  sliceAxis,
  square,
  sub,
  tanh,
  toFlat,
  type Value,
  zeros,
} from 'omai-engine/tensor'

const N = 32
const T = 60

/** A random recurrent matrix rescaled to spectral radius 1, a fixed input sequence and a unit adjoint. */
const BASE = (() => {
  const r = new Generator(7)
  const g = r.normal([N, N])
  const { re, im } = eigvals(g)
  const imag = toFlat(im)
  const radius = Math.max(...toFlat(re).map((a, i) => Math.hypot(a, imag[i] ?? 0)))
  const x = mul(0.5, r.normal([T, N]))
  const v = r.normal([N])
  return { w: div(g, radius), x, v: div(v, norm(v)) }
})()

/**
 * Backpropagate a unit adjoint from h_T through k steps: v ← v · diag(φ'(a_t)) · W. Returns ‖v‖ after each step,
 * for tanh and for a linear recurrence with the same weights.
 */
function adjointNorms(rho: number) {
  const w = mul(rho, BASE.w)
  // Forward pass with tanh, storing the derivative 1 − h² at each step.
  let h: Value = zeros([N])
  const deriv: Value[] = []
  for (let t = 0; t < T; t++) {
    h = tanh(add(matmul(w, h), reshape(sliceAxis(BASE.x, 0, t, t + 1), [N])))
    deriv.push(sub(1, square(h)))
  }
  let vTanh: Value = BASE.v
  let vLin: Value = BASE.v
  const tanhNorms = [1]
  const linNorms = [1]
  for (let k = 1; k < T; k++) {
    vTanh = matmul(mul(vTanh, deriv[T - k]), w)
    vLin = matmul(vLin, w)
    tanhNorms.push(item(norm(vTanh)))
    linNorms.push(item(norm(vLin)))
  }
  return { tanhNorms, linNorms }
}

const FLOOR = 1e-12
const CEIL = 1e20
const clip = (v: number) => Math.min(Math.max(v, FLOOR), CEIL)
const LAGS = Array.from({ length: T }, (_, k) => k)

/** Whole decades around the positive values: a log axis that grows only in decade steps. */
function decades(values: readonly number[]): [number, number] {
  const positive = values.filter((v) => v > 0 && Number.isFinite(v))
  const lo = Math.min(...positive)
  const hi = Math.max(...positive)
  return [10 ** Math.floor(Math.log10(lo)), 10 ** Math.ceil(Math.log10(hi))]
}

/** Norm of the backpropagated gradient against the number of time steps it travels. */
export function GradientDecay() {
  const { values, set } = useParams({ rho: 1 })
  const { rho } = values
  const t = useTokens()
  const { tanhNorms, linNorms } = useMemo(() => adjointNorms(rho), [rho])

  const curves = useMemo(
    () => ({
      tanh: tanhNorms.map(clip),
      linear: linNorms.map(clip),
      power: LAGS.map((k) => clip(rho ** k)),
    }),
    [tanhNorms, linNorms, rho],
  )
  const yRange = useHeldRange(decades([...curves.tanh, ...curves.linear, ...curves.power]))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'tanh RNN', x: LAGS, y: curves.tanh, colour: t.tab0 },
            { name: 'linear RNN', x: LAGS, y: curves.linear, colour: t.tab1 },
            { name: '$\\rho^k$', x: LAGS, y: curves.power, colour: t.muted, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'steps back in time $k$', limits: [0, T - 1] },
          y: { label: 'gradient norm', scale: 'log', limits: yRange },
        },
      ),
    [curves, yRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Gradients through time"
      caption="A 32-unit RNN with random recurrent weights scaled to spectral radius $\rho$ runs for 60 steps. A unit gradient at the last step is propagated backwards with the Jacobians $\mathrm{diag}(\phi'(\mathbf{a}_t))\,\mathbf{W}$. Its norm after $k$ steps is the size of the signal that reaches a state $k$ steps in the past. The linear network follows $\rho^k$ up to a constant: it vanishes for $\rho < 1$ and explodes for $\rho > 1$. The tanh network multiplies by $\phi' \leq 1$ at every step, so its gradient is usually smaller than the linear one. For large $\rho$ its units saturate and $\phi'$ shrinks, so the gradient grows far more slowly than $\rho^k$, but it can still grow."
      controls={
        <NumberField
          label="spectral radius $\rho$"
          value={rho}
          onChange={(v) => set({ rho: v })}
          min={0.5}
          max={2}
          step={0.05}
        />
      }
      readouts={[
        { label: '‖gradient‖ after 30 steps, tanh', value: formatNumber(tanhNorms[30]) },
        { label: 'linear', value: formatNumber(linNorms[30]) },
        { label: '$\\rho^{30}$', value: formatNumber(rho ** 30) },
      ]}
    >
      <ResponsiveChart aspect={720 / 320} narrowAspect={350 / 320} build={build} />
    </FigureFrame>
  )
}
