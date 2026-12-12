import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Button } from '@/components/ui/button'
import { rk4 } from '../../_shared/control'

const DT = 0.02
const T_END = 40
/** A load disturbance steps onto the plant input at this time, to show how each action rejects it. */
const T_DIST = 20
const DIST = 0.5
const U_MAX = 2

type Result = { t: number[]; y: number[]; u: number[] }

/**
 * Plant 1/(s+1)³ in companion form: y = x₁, ẏ = x₂. The controller is u = Kp·e + Ki·∫e − Kd·ẏ, with the derivative
 * acting on the measurement so that a reference step gives no derivative kick.
 */
function simulate(kp: number, ki: number, kd: number, limit: boolean, antiWindup: boolean): Result {
  const control = (s: number[]) => {
    const e = 1 - s[0]
    const raw = kp * e + ki * s[3] - kd * s[1]
    const u = limit ? Math.max(-U_MAX, Math.min(U_MAX, raw)) : raw
    // Conditional integration: stop integrating while the actuator is saturated and the error would push it further.
    const freeze = limit && antiWindup && Math.abs(raw) > U_MAX && Math.sign(e) === Math.sign(raw)
    return { e, u, freeze }
  }
  const t: number[] = []
  const y: number[] = []
  const u: number[] = []
  let s = [0, 0, 0, 0]
  const steps = Math.round(T_END / DT)
  for (let k = 0; k <= steps; k++) {
    const d = k * DT >= T_DIST ? DIST : 0
    const f = (z: number[]) => {
      const c = control(z)
      return [z[1], z[2], -z[0] - 3 * z[1] - 3 * z[2] + c.u + d, c.freeze ? 0 : c.e]
    }
    t.push(k * DT)
    y.push(s[0])
    u.push(control(s).u)
    s = rk4(f, s, DT)
    if (!Number.isFinite(s[0]) || Math.abs(s[0]) > 50) break
  }
  return { t, y, u }
}

function metrics({ t, y, u }: Result) {
  const before = t.findIndex((v) => v >= T_DIST)
  if (before < 0) return null
  const final = y[before - 1]
  const peak = Math.max(...y.slice(0, before))
  let settle = 0
  for (let i = 0; i < before; i++) if (Math.abs(y[i] - final) > 0.02 * Math.abs(final)) settle = t[i]
  const tail = y.slice(before - 100, before)
  // Bounded and nearly still over the two seconds before the disturbance; otherwise the loop is unstable or too slow.
  const settled = Math.max(...tail) - Math.min(...tail) < 0.1 * Math.max(Math.abs(final), 0.1)
  return {
    overshoot: Math.max(0, ((peak - final) / Math.abs(final)) * 100),
    settle,
    error: 1 - final,
    settled,
    uPeak: Math.max(...u.map(Math.abs)),
  }
}

// Ziegler–Nichols ultimate-gain rules for this plant: Ku = 8, Tu = 2π/√3.
const TU = (2 * Math.PI) / Math.sqrt(3)
const ZN = { kp: 4.8, ki: 4.8 / (TU / 2), kd: 4.8 * (TU / 8) }

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

export function PidStepResponse() {
  const tokens = useTokens()
  const { values, set } = useParams({ kp: 1, ki: 0, kd: 0, limit: false as boolean, antiWindup: false as boolean })
  const { kp, ki, kd, limit, antiWindup } = values

  const result = useMemo(() => simulate(kp, ki, kd, limit, antiWindup), [kp, ki, kd, limit, antiWindup])
  const m = metrics(result)
  const setAll = (p: number, i: number, d: number) => set({ kp: p, ki: i, kd: d })

  const buildOutput = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'reference r', x: [0, T_END], y: [1, 1], colour: tokens.muted },
            { name: 'output y', x: result.t, y: result.y, colour: tokens.tab0 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'time t', limits: [0, T_END] },
          y: { label: 'output y', limits: [-0.5, 2.5] },
        },
      ),
    [result, tokens],
  )
  const uRange = useHeldRange(niceRange(padRange(extentOf(result.u) ?? [0, 1], 0.04)))
  const buildControl = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'control u', x: result.t, y: result.u, colour: tokens.tab1 }])], {
        figure: fig,
        x: { label: 'time t', limits: [0, T_END] },
        y: { label: 'control u', limits: uRange },
      }),
    [result, uRange, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="PID control of a third-order lag"
      caption={`Unit step response of the plant 1/(s+1)³ under PID control, with a load disturbance of ${DIST} added to the plant input at t = ${T_DIST}. With P only the output settles short of the reference, with error 1/(1+Kp). Integral gain drives that error to zero, faster for larger Ki, and does the same for the disturbance, at the cost of more overshoot. Derivative gain adds damping. The Ziegler–Nichols settings (Kp = 4.8, Ki = 2.65, Kd = 2.18) respond fast but overshoot by about half. With the actuator limited to |u| ≤ ${U_MAX}, the integrator keeps accumulating while the input is saturated and the overshoot grows (windup); anti-windup stops the integration while saturated.`}
      controls={
        <>
          <NumberField
            label="proportional gain Kp"
            value={kp}
            onChange={(v) => set({ kp: v })}
            min={0}
            max={10}
            step={0.05}
          />
          <NumberField
            label="integral gain Ki"
            value={ki}
            onChange={(v) => set({ ki: v })}
            min={0}
            max={5}
            step={0.05}
          />
          <NumberField
            label="derivative gain Kd"
            value={kd}
            onChange={(v) => set({ kd: v })}
            min={0}
            max={4}
            step={0.05}
          />
          <Toggle label={`actuator limit |u| ≤ ${U_MAX}`} value={limit} onChange={(v) => set({ limit: v })} />
          <Toggle label="anti-windup" value={antiWindup} onChange={(v) => set({ antiWindup: v })} />
          <Button variant="outline" size="sm" onClick={() => setAll(4, 0, 0)}>
            P only
          </Button>
          <Button variant="outline" size="sm" onClick={() => setAll(ZN.kp, ZN.ki, ZN.kd)}>
            Ziegler–Nichols
          </Button>
        </>
      }
      readouts={
        m && m.settled
          ? [
              { label: 'overshoot of final value', value: `${formatNumber(m.overshoot)} %` },
              {
                label: '2 % settling time',
                value: m.settle > T_DIST - 1 ? `> ${T_DIST - 1} s` : `${formatNumber(m.settle)} s`,
              },
              { label: 'steady-state error', value: formatNumber(Math.abs(m.error) < 5e-4 ? 0 : m.error) },
              { label: 'peak |u|', value: formatNumber(m.uPeak) },
            ]
          : [{ label: 'closed loop', value: 'unstable or not settled by t = 20' }]
      }
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 260} narrowAspect={1.6} build={buildOutput} />
        <ResponsiveChart aspect={720 / 170} narrowAspect={2.4} build={buildControl} />
      </div>
    </FigureFrame>
  )
}
