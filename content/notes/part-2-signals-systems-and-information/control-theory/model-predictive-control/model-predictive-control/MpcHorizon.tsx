import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { boxQp } from 'omai-engine/optim'
import { toFlat } from 'omai-engine/tensor'
import { dlqr, type Mat } from '../../_shared/control'

const H = 0.2
const STEPS = 60
const X0 = [-5, 0]
/** Double integrator (position, velocity) under a zero-order hold. */
const A: Mat = [
  [1, H],
  [0, 1],
]
const B = [(H * H) / 2, H]
const Q: Mat = [
  [1, 0],
  [0, 0],
]
const R = 0.01
const LQR = dlqr(A, [[B[0]], [B[1]]], Q, [[R]])

const step = (x: number[], u: number) => [x[0] + H * x[1] + B[0] * u, x[1] + B[1] * u]

/**
 * Condensed QP for horizon N: predicted states are X = Φx + ΓU, and the cost is ½UᵀHU + (Fx)ᵀU + const, where
 * H = 2(ΓᵀQ̄Γ + R·I) and F = 2ΓᵀQ̄Φ. Q̄ is block diagonal with Q, and P (or Q) on the last block.
 */
function condense(n: number, terminal: boolean) {
  // Aʲ⁻¹⁻ⁱB for the double integrator is (B₀ + (j−1−i)·H·B₁, B₁).
  const gamma = (j: number, i: number) => (i < j ? [B[0] + (j - 1 - i) * H * B[1], B[1]] : [0, 0])
  const weight = (j: number): Mat => (j === n && terminal ? LQR.P : Q)
  const Hm: number[][] = Array.from({ length: n }, () => new Array(n).fill(0))
  const F: number[][] = Array.from({ length: n }, () => [0, 0])
  for (let j = 1; j <= n; j++) {
    const W = weight(j)
    // Aʲ = [[1, jH], [0, 1]]
    const Aj = [
      [1, j * H],
      [0, 1],
    ]
    for (let a = 0; a < n; a++) {
      const ga = gamma(j, a)
      if (!ga[0] && !ga[1]) continue
      const wg = [W[0][0] * ga[0] + W[0][1] * ga[1], W[1][0] * ga[0] + W[1][1] * ga[1]]
      for (let b = 0; b < n; b++) {
        const gb = gamma(j, b)
        Hm[a][b] += 2 * (wg[0] * gb[0] + wg[1] * gb[1])
      }
      for (let c = 0; c < 2; c++) F[a][c] += 2 * (wg[0] * Aj[0][c] + wg[1] * Aj[1][c])
    }
  }
  for (let a = 0; a < n; a++) Hm[a][a] += 2 * R
  return { Hm, F }
}

function runMpc(n: number, umax: number, terminal: boolean) {
  const { Hm, F } = condense(n, terminal)
  let x = [...X0]
  let warm = new Array(n).fill(0)
  const lower = new Array(n).fill(-umax)
  const upper = new Array(n).fill(umax)
  const pos: number[] = []
  const u: number[] = []
  const plans: number[][] = []
  let cost = 0
  for (let k = 0; k < STEPS; k++) {
    const f = F.map((row) => row[0] * x[0] + row[1] * x[1])
    // The box-constrained QP min ½UᵀHU + fᵀU, |U| ≤ umax, warm-started from the shifted previous plan.
    const plan = toFlat(boxQp(Hm, f, lower, upper, { x0: warm }).x)
    // The predicted positions of this plan, for the "plan at step k" overlay.
    let xp = [...x]
    plans.push([x[0], ...plan.map((v) => (xp = step(xp, v))[0])])
    pos.push(x[0])
    u.push(plan[0])
    cost += x[0] ** 2 + R * plan[0] ** 2
    x = step(x, plan[0])
    warm = [...plan.slice(1), plan[plan.length - 1]]
  }
  pos.push(x[0])
  return { pos, u, plans, cost }
}

function runSaturatedLqr(umax: number) {
  let x = [...X0]
  const pos: number[] = []
  const u: number[] = []
  let cost = 0
  for (let k = 0; k < STEPS; k++) {
    const uk = Math.max(-umax, Math.min(umax, -(LQR.K[0][0] * x[0] + LQR.K[0][1] * x[1])))
    pos.push(x[0])
    u.push(uk)
    cost += x[0] ** 2 + R * uk ** 2
    x = step(x, uk)
  }
  pos.push(x[0])
  return { pos, u, cost }
}

const T = Array.from({ length: STEPS + 1 }, (_, k) => k * H)

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

export function MpcHorizon() {
  const tokens = useTokens()
  const { values, set } = useParams({ horizon: 3, umax: 1, terminal: true as boolean, at: 0 })

  const mpc = useMemo(
    () => runMpc(values.horizon, values.umax, values.terminal),
    [values.horizon, values.umax, values.terminal],
  )
  const sat = useMemo(() => runSaturatedLqr(values.umax), [values.umax])

  const k = values.at
  const plan = mpc.plans[k]
  const overshoot = Math.max(0, ...mpc.pos)

  const buildPosition = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'target', x: [0, STEPS * H], y: [0, 0], colour: tokens.muted },
            { name: 'MPC', x: T, y: mpc.pos, colour: tokens.tab0 },
            { name: 'saturated LQR', x: T, y: sat.pos, colour: tokens.tab1, dash: 'dashed' },
            { name: 'plan made at step k', x: plan.map((_, j) => (k + j) * H), y: plan, colour: tokens.tab2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'time t (s)', limits: [0, STEPS * H] },
          y: { label: 'position', limits: [-6, 5] },
        },
      ),
    [mpc, sat, plan, k, tokens],
  )
  const uRange = useHeldRange(niceRange(padRange(extentOf([...mpc.u, ...sat.u]) ?? [0, 1], 0.04)))
  const buildInput = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'MPC input', x: T.slice(0, STEPS), y: mpc.u, colour: tokens.tab0 },
            { name: 'saturated LQR input', x: T.slice(0, STEPS), y: sat.u, colour: tokens.tab1, dash: 'dashed' },
            // The input limits ±u_max, as one broken line without a legend entry.
            {
              x: [0, STEPS * H, NaN, 0, STEPS * H],
              y: [values.umax, values.umax, NaN, -values.umax, -values.umax],
              colour: tokens.muted,
              width: 1,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'time t (s)', limits: [0, STEPS * H] },
          y: { label: 'input u', limits: uRange },
        },
      ),
    [mpc, sat, values.umax, uRange, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Receding horizon with an input limit"
      caption="A unit mass starts at position −5, at rest, and must be brought to 0 with a force limited to |u| ≤ u_max; sample time 0.2 s, stage cost position² + 0.01·u². At every step MPC solves a quadratic program over the next N inputs, applies the first, and re-plans. The coloured segment is the plan made at step k: the controller only ever executes its first move. The dashed curve clips the unconstrained LQR input at the limit instead, and overshoots because it does not know the limit is coming. Short horizons without a terminal cost can fail to converge at all; the terminal cost xᵀPx from the LQR makes even N = 1 behave like saturated LQR, and a longer horizon lets the controller brake in time."
      controls={
        <>
          <NumberField
            label="horizon N (steps)"
            value={values.horizon}
            onChange={(v) => set({ horizon: v })}
            min={1}
            max={30}
            step={1}
            integer
          />
          <NumberField
            label="input limit u_max"
            value={values.umax}
            onChange={(v) => set({ umax: v })}
            min={0.25}
            max={3}
            step={0.05}
          />
          <Toggle label="terminal cost xᵀPx" value={values.terminal} onChange={(v) => set({ terminal: v })} />
          <NumberField
            label="show plan at step k"
            value={values.at}
            onChange={(v) => set({ at: v })}
            min={0}
            max={STEPS - 1}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'cost, MPC', value: formatNumber(mpc.cost) },
        { label: 'cost, saturated LQR', value: formatNumber(sat.cost) },
        { label: 'MPC overshoot past 0', value: formatNumber(overshoot) },
        { label: 'final position (12 s)', value: formatNumber(mpc.pos[STEPS]) },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 260} narrowAspect={1.6} build={buildPosition} />
        <ResponsiveChart aspect={720 / 180} narrowAspect={2.2} build={buildInput} />
      </div>
    </FigureFrame>
  )
}
