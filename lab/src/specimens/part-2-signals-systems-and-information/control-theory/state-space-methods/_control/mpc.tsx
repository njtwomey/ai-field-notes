/**
 * "Control: from LQR to MPC": the sampled double integrator under bounded force, regulated by receding-horizon MPC
 * (omai-engine's `control.linearMpc` planned by `control.recedingHorizon`, terminal weight the LQR cost-to-go from
 * `control.dlqr`) and by the LQR gain with its input clipped (the same loop with a one-step planner). The soft velocity
 * bound is a condensed QP in (U, s) solved by `quadprog` (interior point) with `linearMpc`'s Hessian. The player walks
 * the closed loop; at each step the MPC plan (predicted states and inputs over the horizon) is drawn against what was
 * applied.
 */
import { control } from 'omai-engine/dynamics'
import { qpInteriorPoint, quadprog } from 'omai-engine/optim'
import { eye, matmul, toArray, toFlat, type Value } from 'omai-engine/tensor'
import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import { extentOf, type Figure, padRange } from 'omai-render/figure'
import {
  ControlPanel,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { useHeldRange } from '@lab/kit/plot/data'

const fmt = (v: number) => formatNumber(v)
const DT = 0.1
const STEPS = 80
const A = [
  [1, DT],
  [0, 1],
]
const B = [[0.5 * DT * DT], [DT]]
const Q = [
  [1, 0],
  [0, 0.1],
]
/** The plant the loop runs on: one step of the sampled double integrator. */
const plant = (x: readonly number[], u: readonly number[]) => {
  const [p = 0, v = 0] = x
  const f = u[0] ?? 0
  return [p + DT * v + 0.5 * DT * DT * f, v + DT * f]
}

/** A value that follows another after it has stopped changing for `ms` (the MPC run follows a drag once it rests). */
function useSettled<T>(value: T, ms = 250): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/**
 * MPC with the soft velocity bound |v_k| ≤ v_max + s_k, s_k ≥ 0, paid for by ρ Σ s_k²: the condensed QP in (U, s) with
 * the predictions x_{k+1} = A^{k+1} x0 + Σ_{j≤k} A^{k−j} B u_j, the input Hessian taken from `linearMpc`.
 */
function softPlanner(horizon: number, uMax: number, vMax: number, R: number, rho: number, Pf: number[][]) {
  const N = horizon
  const hessian = control.linearMpc({ A, B, Q, R: [[R]], Qf: Pf, horizon }).hessian
  const powers: Value[] = [eye(2)]
  for (let k = 1; k <= N; k++) powers.push(matmul(A, powers[k - 1] ?? eye(2)))
  const Phi = powers.slice(1).map((p) => toArray(p) as number[][])
  const AB = powers.map((p) => toFlat(matmul(p, B)))
  const gamma = (k: number, j: number, row: number) => (j <= k ? (AB[k - j]?.[row] ?? 0) : 0)
  const W = (k: number) => (k === N - 1 ? Pf : Q)
  const w = (k: number, r: number, c: number) => W(k)[r]?.[c] ?? 0
  // Γᵀ Q̄ (N × 2N), for the linear term 2 Γᵀ Q̄ Φ x0.
  const GtQ = Array.from({ length: N }, (_, j) =>
    Array.from({ length: 2 * N }, (_, c) => {
      const k = Math.floor(c / 2)
      return gamma(k, j, 0) * w(k, 0, c % 2) + gamma(k, j, 1) * w(k, 1, c % 2)
    }),
  )
  const nz = 2 * N
  const P = Array.from({ length: nz }, (_, i) =>
    Array.from({ length: nz }, (_, j) => (i < N && j < N ? (hessian[i * N + j] ?? 0) : i === j ? 2 * rho : 0)),
  )
  const lb = Array.from({ length: nz }, (_, i) => (i < N ? -uMax : 0))
  const ub = Array.from({ length: nz }, (_, i) => (i < N ? uMax : Number.POSITIVE_INFINITY))
  return {
    solve(x0: readonly number[]): control.MpcPlan {
      const [p0 = 0, v0 = 0] = x0
      const free = Phi.map((m) => [0, 1].map((r) => (m[r]?.[0] ?? 0) * p0 + (m[r]?.[1] ?? 0) * v0))
      const flat = free.flat()
      const q = [
        ...GtQ.map((row) => 2 * row.reduce((acc, v, c) => acc + v * (flat[c] ?? 0), 0)),
        ...new Array<number>(N).fill(0),
      ]
      const G: number[][] = []
      const h: number[] = []
      for (let k = 0; k < N; k++)
        for (const sign of [1, -1]) {
          const row = new Array<number>(nz).fill(0)
          for (let j = 0; j <= k; j++) row[j] = sign * gamma(k, j, 1)
          row[N + k] = -1
          G.push(row)
          h.push(vMax - sign * (free[k]?.[1] ?? 0))
        }
      const s = quadprog({ P, q, G, h, lb, ub }, { method: qpInteriorPoint })
      const U = toFlat(s.x).slice(0, N)
      const states = free.map((f, k) =>
        [0, 1].map((r) => (f[r] ?? 0) + U.reduce((acc, u, j) => acc + gamma(k, j, r) * u, 0)),
      )
      return { u: [U[0] ?? 0], controls: U.map((u) => [u]), states, cost: s.fun, status: s.status }
    },
  }
}

type Run = {
  t: number[]
  p: number[]
  v: number[]
  u: number[]
  cost: number
  plans: { p: number[]; v: number[]; u: number[] }[]
  status: string[]
}

/** The receding-horizon loop, recorded at every step with its plan. */
function mpcRun(
  horizon: number,
  uMax: number,
  vMax: number | null,
  R: number,
  x0: [number, number],
  rho: number | null,
): Run {
  const Pf = toArray(control.dlqr(A, B, Q, [[R]]).S) as number[][]
  const base = { A, B, Q, R: [[R]], Qf: Pf, horizon, uMin: -uMax, uMax, method: 'interior-point' as const }
  const free = control.linearMpc(base)
  const bounded =
    vMax === null
      ? free
      : rho === null
        ? control.linearMpc({
            ...base,
            xMin: [Number.NEGATIVE_INFINITY, -vMax],
            xMax: [Number.POSITIVE_INFINITY, vMax],
          })
        : softPlanner(horizon, uMax, vMax, R, rho, Pf)
  // A step with no feasible plan drops the state bound for that step, and says so in its status.
  const plans: control.MpcPlan[] = []
  const planner = {
    solve: (x: readonly number[]) => {
      let plan = bounded.solve(x)
      if (plan.status !== 'optimal') plan = { ...free.solve(x), status: `${plan.status}: state bounds dropped` }
      plans.push(plan)
      return plan
    },
  }
  const loop = control.recedingHorizon(planner, plant, x0, { steps: STEPS })
  planner.solve(loop.x)
  const run: Run = { t: [], p: [], v: [], u: [], cost: 0, plans: [], status: [] }
  loop.states.forEach((x, k) => {
    const plan = plans[k]
    const p = x[0] ?? 0
    const v = x[1] ?? 0
    const u = plan?.u[0] ?? 0
    run.t.push(k * DT)
    run.p.push(p)
    run.v.push(v)
    run.u.push(u)
    run.cost += p * p + 0.1 * v * v + R * u * u
    run.plans.push({
      p: [p, ...(plan?.states ?? []).map((s) => s[0] ?? 0)],
      v: [v, ...(plan?.states ?? []).map((s) => s[1] ?? 0)],
      u: (plan?.controls ?? []).map((c) => c[0] ?? 0),
    })
    run.status.push(plan?.status ?? '')
  })
  return run
}

/** The LQR gain with the force clipped to ±uMax (no prediction, so no knowledge of the bounds), as a one-step planner. */
function clippedLqrRun(uMax: number, R: number, x0: [number, number]) {
  const K = toFlat(control.dlqr(A, B, Q, [[R]]).K)
  const force = (x: readonly number[]) =>
    Math.max(-uMax, Math.min(uMax, -((K[0] ?? 0) * (x[0] ?? 0) + (K[1] ?? 0) * (x[1] ?? 0))))
  const clipped = {
    solve: (x: readonly number[]): control.MpcPlan => {
      const u = force(x)
      return { u: [u], controls: [[u]], states: [plant(x, [u])], cost: 0, status: 'optimal' }
    },
  }
  const loop = control.recedingHorizon(clipped, plant, x0, { steps: STEPS })
  const out = { t: [] as number[], p: [] as number[], v: [] as number[], u: [] as number[], cost: 0, K }
  loop.states.forEach((x, k) => {
    const p = x[0] ?? 0
    const v = x[1] ?? 0
    const u = force(x)
    out.t.push(k * DT)
    out.p.push(p)
    out.v.push(v)
    out.u.push(u)
    out.cost += p * p + 0.1 * v * v + R * u * u
  })
  return out
}

export function MpcSpecimen() {
  const tk = useTokens()
  const { values, set } = useParams({
    horizon: 12,
    logR: -1,
    uMax: 1,
    vBound: true as boolean,
    vMax: 1.2,
    soft: false as boolean,
    logRho: 1,
    p0: 4,
    v0: 0,
  })
  const { horizon, logR, uMax, vBound, vMax, soft, logRho, p0, v0 } = values
  const R = 10 ** logR
  const rho = vBound && soft ? 10 ** logRho : null
  // MPC solves up to 81 QPs (a second or more at N = 40 with the soft bound): it follows the controls once they rest.
  const inputs = useMemo(
    () => ({ horizon, uMax, vMax: vBound ? vMax : null, R, x0: [p0, v0] as [number, number], rho }),
    [horizon, uMax, vBound, vMax, R, p0, v0, rho],
  )
  const settled = useSettled(inputs)
  const mpc = useMemo(
    () => mpcRun(settled.horizon, settled.uMax, settled.vMax, settled.R, settled.x0, settled.rho),
    [settled],
  )
  const lqr = useMemo(() => clippedLqrRun(uMax, R, [p0, v0]), [uMax, R, p0, v0])
  const playback = usePlayback(mpc.t.length, { fps: 60 })
  const i = Math.min(playback.frame, mpc.t.length - 1)
  const plan = mpc.plans[i] ?? { p: [], v: [], u: [] }
  const ti = mpc.t[i] ?? 0
  const planT = plan.p.map((_, k) => ti + k * DT)
  const planUT = plan.u.map((_, k) => ti + k * DT)
  const vMaxSeen = (vs: number[]) => Math.max(...vs.map(Math.abs))
  const infeasible = mpc.status.filter((s) => s !== 'optimal').length
  const slack =
    settled.vMax === null ? 0 : Math.max(0, ...plan.v.slice(1).map((v) => Math.abs(v) - (settled.vMax ?? 0)))
  const slice = (xs: number[]) => xs.slice(0, i + 1)
  const tRange: [number, number] = [0, STEPS * DT + 0.1 * horizon * DT]
  const fin = (vs: number[]) => vs.filter(Number.isFinite)
  const posRange = useHeldRange(padRange(extentOf(fin([...mpc.p, ...lqr.p, ...plan.p])) ?? [-1, 1], 0.05), `${p0}`)
  const velRange = useHeldRange(
    padRange(extentOf(fin([...mpc.v, ...lqr.v, ...plan.v, ...(vBound ? [vMax, -vMax] : [])])) ?? [-1, 1], 0.05),
    `${p0}`,
  )
  const vLines = vBound ? [vMax, -vMax] : []
  const buildPhase = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines({ y: vLines }, { colour: tk.muted, dash: 'dashed' }),
          lines([
            {
              name: 'whole runs',
              x: [...mpc.p, Number.NaN, ...lqr.p],
              y: [...mpc.v, Number.NaN, ...lqr.v],
              colour: tk.muted,
              width: 1,
            },
            { name: 'MPC', x: slice(mpc.p), y: slice(mpc.v), colour: tk.tab0 },
            { name: 'clipped LQR', x: slice(lqr.p), y: slice(lqr.v), colour: tk.tab2 },
            { name: 'MPC plan at t', x: plan.p, y: plan.v, colour: tk.tab0, dash: 'dashed' },
          ]),
          points([
            { name: 'MPC', x: [mpc.p[i] ?? 0], y: [mpc.v[i] ?? 0], colour: tk.tab0 },
            { name: 'clipped LQR', x: [lqr.p[i] ?? 0], y: [lqr.v[i] ?? 0], colour: tk.tab2 },
          ]),
        ],
        {
          figure: fig,
          title: 'phase plane',
          x: { label: 'position p', limits: [-5.5, 5.5] },
          y: { label: 'velocity v', limits: [-3.2, 3.2] },
        },
      ),
    [vBound, vMax, mpc, lqr, plan, i, tk],
  )
  const buildPos = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'whole runs',
              x: [...mpc.t, Number.NaN, ...lqr.t],
              y: [...mpc.p, Number.NaN, ...lqr.p],
              colour: tk.muted,
              width: 1,
            },
            { name: 'MPC', x: slice(mpc.t), y: slice(mpc.p), colour: tk.tab0 },
            { name: 'clipped LQR', x: slice(lqr.t), y: slice(lqr.p), colour: tk.tab2 },
            { name: 'MPC plan', x: planT, y: plan.p, colour: tk.tab0, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 't (s)', limits: tRange },
          y: { label: 'position p', limits: posRange },
          legend: false,
        },
      ),
    [mpc, lqr, plan, i, posRange, tRange[1], tk],
  )
  const buildVel = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines({ y: vLines }, { colour: tk.muted, dash: 'dashed' }),
          lines([
            {
              name: 'whole runs',
              x: [...mpc.t, Number.NaN, ...lqr.t],
              y: [...mpc.v, Number.NaN, ...lqr.v],
              colour: tk.muted,
              width: 1,
            },
            { name: 'MPC', x: slice(mpc.t), y: slice(mpc.v), colour: tk.tab0 },
            { name: 'clipped LQR', x: slice(lqr.t), y: slice(lqr.v), colour: tk.tab2 },
            { name: 'MPC plan', x: planT, y: plan.v, colour: tk.tab0, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 't (s)', limits: tRange },
          y: { label: 'velocity v', limits: velRange },
          legend: false,
        },
      ),
    [vBound, vMax, mpc, lqr, plan, i, velRange, tRange[1], tk],
  )
  const buildForce = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines({ y: [uMax, -uMax] }, { colour: tk.muted, dash: 'dashed' }),
          lines([
            { name: 'MPC', x: slice(mpc.t), y: slice(mpc.u), colour: tk.tab0 },
            { name: 'clipped LQR', x: slice(lqr.t), y: slice(lqr.u), colour: tk.tab2 },
            { name: 'MPC plan', x: planUT, y: plan.u, colour: tk.tab0, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 't (s)', limits: tRange },
          y: { label: 'force u', limits: [-3.2, 3.2] },
          legend: false,
        },
      ),
    [uMax, mpc, lqr, plan, i, tRange[1], tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Control: from LQR to MPC"
      purpose="LQR is optimal with no constraints; clipping its force respects the actuator but not the state bound. MPC solves a constrained quadratic program over a horizon at every step and applies only the first input: the receding horizon."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · MPC design" columns={2}>
            <NumberField
              label="horizon N (steps)"
              value={horizon}
              onChange={(v) => set({ horizon: v })}
              min={1}
              max={40}
              step={1}
              integer
            />
            <NumberField
              label="log₁₀ force weight R"
              value={logR}
              onChange={(v) => set({ logR: v })}
              min={-2}
              max={1}
              step={0.1}
            />
          </ControlPanel>
          <ControlPanel title="2 · constraints" columns={3}>
            <NumberField
              label="force bound |u| ≤ u_max"
              value={uMax}
              onChange={(v) => set({ uMax: v })}
              min={0.2}
              max={3}
              step={0.05}
            />
            <Toggle label="velocity bound |v| ≤ v_max" value={vBound} onChange={(v) => set({ vBound: v })} />
            <NumberField label="v_max" value={vMax} onChange={(v) => set({ vMax: v })} min={0.3} max={3} step={0.05} />
            <Toggle label="soft velocity bound (slack)" value={soft} onChange={(v) => set({ soft: v })} />
            <NumberField
              label="log₁₀ slack weight ρ"
              value={logRho}
              onChange={(v) => set({ logRho: v })}
              min={-1}
              max={4}
              step={0.1}
            />
          </ControlPanel>
          <ControlPanel title="3 · time t" columns={1}>
            <Player controller={playback} stamp={(k) => `t = ${(k * DT).toFixed(1)} s`} />
          </ControlPanel>
        </div>
      }
      playback={playback}
      readouts={[
        { label: 't', value: `${fmt(ti)} s` },
        { label: 'MPC force u(t)', value: fmt(mpc.u[i] ?? Number.NaN) },
        { label: 'plan status', value: mpc.status[i] ?? '' },
        ...(settled.rho !== null ? [{ label: 'planned excess over v_max', value: fmt(slack) }] : []),
        { label: 'cost Σ p² + 0.1v² + Ru² (MPC, clipped LQR)', value: `${fmt(mpc.cost)}, ${fmt(lqr.cost)}` },
        { label: 'max |v| (MPC, clipped LQR)', value: `${fmt(vMaxSeen(mpc.v))}, ${fmt(vMaxSeen(lqr.v))}` },
        { label: 'LQR gain K', value: lqr.K.map(fmt).join(', ') },
        { label: 'steps with no feasible plan', value: infeasible },
      ]}
      caption={`The sampled double integrator (Δt = ${DT} s) starts at (p₀, v₀) and is driven to rest at the origin with Q = diag(1, 0.1) and force weight R. Drag the start point on the phase plane. Play to walk the closed loop: solid lines are what happened up to t (MPC in the first colour, LQR with its force clipped to ±u_max in the third), the dashed line is the MPC plan made at t over its horizon of N steps, and grey shows each whole run. Dashed horizontal lines are the bounds. Clipped LQR saturates and overshoots the velocity bound; MPC brakes early because its plan sees the bound coming. With a short horizon MPC is myopic and can still run into the bound (a step with no feasible plan drops the state bound and is counted); with a long one its first move approaches the constrained optimum. With no active constraint MPC's first input equals the LQR input, since its terminal weight is the LQR cost-to-go. Switch on the soft velocity bound to give the bound a slack s ≥ 0 per step, |v| ≤ v_max + s, paid for by ρs² in the objective: every plan is then feasible (no step drops the bound), and the plan leans past v_max by as much as the trade with the tracking cost is worth, less as ρ grows. Adding a linear penalty λs with λ above the bound's multiplier would make the penalty exact. The MPC run follows the controls once they rest.`}
    >
      <div className="grid gap-2 md:grid-cols-[1fr_1.3fr]">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 420}
          narrowAspect={0.75}
          build={buildPhase}
          overlay={
            <DraggablePoints
              points={[[p0, v0]]}
              constrain={inBox([-5, 5], [-1.2, 1.2])}
              onChange={(p) => {
                const q = p[0]
                if (q) set({ p0: Math.round(q[0] * 100) / 100, v0: Math.round(q[1] * 100) / 100 })
              }}
              colour={tk.fg}
              labels={['start']}
            />
          }
        />
        <div className="flex min-w-0 flex-col gap-1">
          <ResponsiveChart className="min-w-0" aspect={720 / 140} narrowAspect={3} build={buildPos} group="mpc" />
          <ResponsiveChart className="min-w-0" aspect={720 / 140} narrowAspect={3} build={buildVel} group="mpc" />
          <ResponsiveChart className="min-w-0" aspect={720 / 140} narrowAspect={3} build={buildForce} group="mpc" />
        </div>
      </div>
    </FigureFrame>
  )
}
