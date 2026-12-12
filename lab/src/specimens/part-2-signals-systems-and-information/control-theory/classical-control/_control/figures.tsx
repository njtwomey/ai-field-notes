/**
 * PID step response with actuator limits: omai-engine's `control.pid` controller (derivative on the measurement,
 * filtered) closed around 1/(s + 1)³ by `control.pidLoopAlgorithm` (the plant discretised exactly with a zero-order
 * hold), stepped through with `iterate`. The unlimited controller output is the same controller without limits stepped
 * from each sample's memory.
 */
import { control } from 'omai-engine/dynamics'
import { tf } from 'omai-engine/systems'
import { iterate } from 'omai-engine/trace'
import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, padRange } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  Player,
  ResponsiveChart,
  Select,
  Toggle,
  NumberField,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { useHeldRange } from '@lab/kit/plot/data'

const fmt = (v: number) => formatNumber(v)

/** Several traces as one NaN-separated line: the whole run drawn faintly behind the part played so far. */
function ghost(t: readonly number[], ys: readonly (readonly number[])[]) {
  const x: number[] = []
  const y: number[] = []
  for (const v of ys) {
    x.push(...t, Number.NaN)
    y.push(...v, Number.NaN)
  }
  return { x, y }
}

// ── PID step response ────────────────────────────────────────────────────────────────────────────────────────────────

const PLANT = tf([1], [1, 3, 3, 1]) // 1/(s + 1)³
const DT = 0.02
const T_END = 25
const LIMIT = 1.2

type AntiWindup = 'none' | 'clamping' | 'back-calculation'
const ANTI_WINDUP: { value: AntiWindup; label: string }[] = [
  { value: 'none', label: 'none' },
  { value: 'clamping', label: 'conditional integration' },
  { value: 'back-calculation', label: 'back-calculation' },
]

/** The closed loop over the whole run: time, output, set point, applied and unlimited input, integral, saturation. */
function pidRun(kp: number, ki: number, kd: number, limit: boolean, antiWindup: AntiWindup, setpoint: number) {
  // Back-calculation tracks with time constant T_t = √(T_i T_d) (T_i alone without derivative action, 1 without integral).
  const Ti = ki !== 0 ? kp / ki : Number.POSITIVE_INFINITY
  const Td = kp !== 0 ? kd / kp : 0
  const Tt = Td > 0 && Number.isFinite(Ti) ? Math.sqrt(Ti * Td) : Number.isFinite(Ti) ? Ti : 1
  const options = { kp, ki, kd, dt: DT, tf: 0.05, antiWindup, kb: 1 / Tt }
  const limits = limit ? { outputMin: -LIMIT, outputMax: LIMIT } : {}
  const loop = control.pidLoopAlgorithm(PLANT, control.pid({ ...options, ...limits }), {
    duration: T_END,
    setpoint: (t) => (t >= 1 ? setpoint : 0),
  })
  const states = Array.from(iterate(loop, { maxSteps: Math.round(T_END / DT) }), (s) => s.state)
  const free = control.pid({ ...options, antiWindup: 'none' })
  const samples = states[states.length - 1]?.samples ?? []
  const uRaw = samples.map((s, k) => {
    const memory = states[k]?.ctrl
    return memory ? free.step(memory, s.r, s.y).u : s.u
  })
  return {
    t: samples.map((s) => s.t),
    y: samples.map((s) => s.y),
    r: samples.map((s) => s.r),
    u: samples.map((s) => s.u),
    uRaw,
    integral: samples.map((_, k) => states[k + 1]?.ctrl.integral ?? Number.NaN),
    saturated: samples.filter((s, k) => s.u !== uRaw[k]).length,
  }
}

export function PidSpecimen() {
  const tk = useTokens()
  const { values, set } = useParams({
    kp: 2,
    ki: 1,
    kd: 0.5,
    limit: true as boolean,
    antiWindup: 'none' as AntiWindup,
    setpoint: 1,
  })
  const { kp, ki, kd, limit, antiWindup, setpoint } = values
  const run = useMemo(() => pidRun(kp, ki, kd, limit, antiWindup, setpoint), [kp, ki, kd, limit, antiWindup, setpoint])
  const { t, y, u, uRaw, r } = run
  const peak = Math.max(...y)
  const saturatedFor = run.saturated * DT
  const playback = usePlayback(t.length, { fps: 60 })
  const i = Math.min(playback.frame, t.length - 1)
  const ghostY = useMemo(() => ghost(t, [y]), [t, y])
  const ghostU = useMemo(() => ghost(t, [uRaw, u]), [t, uRaw, u])
  const outRange = useHeldRange(padRange(extentOf([...y, ...r]) ?? [0, 1], 0.05), 'pid')
  const inRange = useHeldRange(padRange(extentOf([...u, ...uRaw]) ?? [0, 1], 0.05), 'pid')
  const tEnd = t[t.length - 1] ?? T_END
  const buildOut = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'set point r', x: t, y: r, colour: tk.muted, dash: 'dashed' },
            { name: 'whole run', x: ghostY.x, y: ghostY.y, colour: tk.muted, width: 1 },
            { name: 'output y', x: t.slice(0, i + 1), y: y.slice(0, i + 1), colour: tk.tab0 },
          ]),
          points([{ name: 'y now', x: [t[i] ?? 0], y: [y[i] ?? 0], colour: tk.tab0 }]),
        ],
        { figure: fig, x: { label: 't (s)', limits: [0, tEnd] }, y: { label: 'output', limits: outRange } },
      ),
    [t, r, y, i, ghostY, outRange, tEnd, tk],
  )
  const buildIn = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'whole run', x: ghostU.x, y: ghostU.y, colour: tk.muted, width: 1 },
            {
              name: 'controller output (unlimited)',
              x: t.slice(0, i + 1),
              y: uRaw.slice(0, i + 1),
              colour: tk.tab3,
              dash: 'dashed',
            },
            { name: 'applied u', x: t.slice(0, i + 1), y: u.slice(0, i + 1), colour: tk.tab2 },
          ]),
          points([{ name: 'u now', x: [t[i] ?? 0], y: [u[i] ?? 0], colour: tk.tab2 }]),
        ],
        { figure: fig, x: { label: 't (s)', limits: [0, tEnd] }, y: { label: 'input', limits: inRange } },
      ),
    [t, u, uRaw, i, ghostU, inRange, tEnd, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="PID step response with actuator limits"
      purpose="Proportional action speeds the response, integral action removes the steady-state error, derivative action damps it; when the actuator saturates the integrator winds up and overshoots unless anti-windup stops it."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · gains" columns={3}>
            <NumberField label="k_p" value={kp} onChange={(v) => set({ kp: v })} min={0} max={6} step={0.05} />
            <NumberField label="k_i" value={ki} onChange={(v) => set({ ki: v })} min={0} max={3} step={0.05} />
            <NumberField label="k_d" value={kd} onChange={(v) => set({ kd: v })} min={0} max={4} step={0.05} />
          </ControlPanel>
          <ControlPanel title="2 · actuator" columns={2}>
            <Toggle label="limit |u| ≤ 1.2" value={limit} onChange={(v) => set({ limit: v })} />
            <Select
              label="anti-windup"
              value={antiWindup}
              options={ANTI_WINDUP}
              onChange={(v) => set({ antiWindup: v })}
            />
          </ControlPanel>
          <ControlPanel title="3 · time" columns={1}>
            <Player controller={playback} stamp={(k) => `t = ${(t[k] ?? 0).toFixed(2)} s`} />
          </ControlPanel>
        </div>
      }
      playback={playback}
      readouts={[
        { label: 'y(t), u(t)', value: `${fmt(y[i] ?? Number.NaN)}, ${fmt(u[i] ?? Number.NaN)}` },
        { label: 'integral state', value: fmt(run.integral[i] ?? Number.NaN) },
        { label: 'overshoot', value: `${fmt(Math.max(0, (100 * (peak - setpoint)) / setpoint))} %` },
        { label: 'final error', value: fmt((r[r.length - 1] ?? 0) - (y[y.length - 1] ?? 0)) },
        { label: 'time saturated', value: `${fmt(saturatedFor)} s` },
      ]}
      caption="Plant 1/(s + 1)³ under a PID controller (derivative on the measurement, filtered with T_f = 0.05 s) sampled every 0.02 s; the set point steps at t = 1 s. Play to watch the loop respond, with the whole run in grey. Drag the set-point line (r) on the top panel (up to 1.1, below the actuator's reach). With the limit on and no anti-windup, the integral keeps growing while u is pinned at 1.2, which is the overshoot; turn anti-windup on to compare."
    >
      <div className="flex flex-col gap-1">
        <ResponsiveChart
          aspect={720 / 260}
          narrowAspect={1.4}
          build={buildOut}
          group="pid-step"
          overlay={
            <DraggableLine
              axis="y"
              value={setpoint}
              onChange={(v) => set({ setpoint: Math.min(1.1, Math.max(0.2, v)) })}
              min={0.2}
              max={1.1}
              step={0.01}
              label="r"
              colour={tk.fg}
            />
          }
        />
        <ResponsiveChart aspect={720 / 180} narrowAspect={2} build={buildIn} group="pid-step" />
      </div>
    </FigureFrame>
  )
}
