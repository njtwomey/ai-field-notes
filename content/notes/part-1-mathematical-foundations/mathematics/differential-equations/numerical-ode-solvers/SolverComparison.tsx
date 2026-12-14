import { useCallback, useMemo } from 'react'
import { cartesian, type Curve, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { backwardEuler, euler, explicitRk, MIDPOINT, rk4 } from 'omai-engine/dynamics/ode'
import { linspace, tensor, toFlat, type Value } from 'omai-engine/tensor'

type V2 = [number, number]
type M2 = [V2, V2]
/** A linear test problem ẋ = A x + b(t) in two dimensions; one-dimensional problems leave the second state at 0. */
type Problem = {
  label: string
  A: M2
  b: (t: number) => V2
  x0: V2
  T: number
  exact: (t: number) => number
  y: [number, number]
}

const PROBLEMS = {
  decay: {
    label: 'decay ẋ = −x',
    A: [
      [-1, 0],
      [0, 0],
    ],
    b: () => [0, 0],
    x0: [1, 0],
    T: 5,
    exact: (t: number) => Math.exp(-t),
    y: [-0.5, 1.2],
  },
  oscillator: {
    label: 'oscillator ẍ = −x',
    A: [
      [0, 1],
      [-1, 0],
    ],
    b: () => [0, 0],
    x0: [1, 0],
    T: 10,
    exact: (t: number) => Math.cos(t),
    y: [-2, 2],
  },
  stiff: {
    label: 'stiff ẋ = −50(x − cos t)',
    A: [
      [-50, 0],
      [0, 0],
    ],
    b: (t: number) => [50 * Math.cos(t), 0],
    x0: [0, 0],
    T: 2,
    exact: (t: number) => (2500 * Math.cos(t) + 50 * Math.sin(t)) / 2501 - (2500 / 2501) * Math.exp(-50 * t),
    y: [-0.5, 1.5],
  },
} satisfies Record<string, Problem>
type ProblemKey = keyof typeof PROBLEMS

const METHODS = ['Euler', 'midpoint', 'RK4', 'implicit Euler'] as const
type Method = (typeof METHODS)[number]
const BOUND = 1e6

/** One of omai-engine's fixed-step steppers for each method; implicit Euler gets the exact Jacobian A. */
function stepperFor(method: Method, h: number, A: M2) {
  if (method === 'Euler') return euler({ dt: h })
  if (method === 'midpoint') return explicitRk(MIDPOINT, { dt: h })
  if (method === 'RK4') return rk4({ dt: h })
  return backwardEuler({ dt: h, jac: () => tensor(A) })
}

/** Solve ẋ = A x + b(t) to time T with n = T/h steps of omai-engine's stepper; the path stops if the state exceeds BOUND. */
function solve(p: Problem, method: Method, h: number) {
  const n = Math.round(p.T / h)
  const f = (s: number, y: Value) => {
    const [y0, y1] = toFlat(y)
    const b = p.b(s)
    return tensor([p.A[0][0] * y0 + p.A[0][1] * y1 + b[0], p.A[1][0] * y0 + p.A[1][1] * y1 + b[1]])
  }
  const stepper = stepperFor(method, h, p.A)
  let state = stepper.init(f, 0, tensor(p.x0), n * h)
  const ts = [0]
  const xs = [p.x0[0]]
  let x: number[] = p.x0
  for (let k = 0; k < n; k++) {
    state = stepper.step(state)
    x = state.status === 'failed' ? [NaN, NaN] : toFlat(state.y)
    if (!(Math.abs(x[0]) < BOUND && Math.abs(x[1]) < BOUND)) return { ts, xs, error: Infinity }
    ts.push((k + 1) * h)
    xs.push(x[0])
  }
  return { ts, xs, error: Math.abs(x[0] - p.exact(n * h)) }
}

const H_GRID = toFlat(linspace(Math.log10(0.005), Math.log10(0.5), 40))

const LOG_H: [number, number] = [Math.log10(0.005), Math.log10(0.5)]

export function SolverComparison() {
  const tk = useTokens()
  const slots = useMemo(() => [tk.tab0, tk.tab1, tk.tab2, tk.tab3], [tk])
  const { values, set } = useParams({ problem: 'decay' as ProblemKey, logH: -1 })
  const { logH, problem } = values
  const h = 10 ** logH
  const p: Problem = PROBLEMS[problem]

  const runs = useMemo(() => METHODS.map((m) => solve(p, m, h)), [p, h])
  const exactT = useMemo(() => toFlat(linspace(0, p.T, 400)), [p])
  const errors = useMemo(
    () =>
      // Clamp so blow-ups and round-off floors stay on a readable log axis.
      METHODS.map((m) => H_GRID.map((lh) => Math.min(1e3, Math.max(1e-14, solve(p, m, 10 ** lh).error)))),
    [p],
  )

  const buildPaths = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'exact', x: exactT, y: exactT.map(p.exact), colour: tk.fg, dash: 'dashed' },
            ...runs.map((r, i): Curve => ({ name: METHODS[i], x: r.ts, y: r.xs, colour: slots[i] })),
          ]),
        ],
        { figure: fig, x: { label: 't', limits: [0, p.T] }, y: { label: 'x', limits: p.y } },
      ),
    [runs, exactT, p, tk, slots],
  )
  const buildErrors = useCallback(
    (fig: Figure) =>
      cartesian([lines(METHODS.map((m, i): Curve => ({ name: m, x: H_GRID, y: errors[i], colour: slots[i] })))], {
        figure: fig,
        x: { label: 'log₁₀ h', limits: LOG_H },
        y: { label: 'error at T', scale: 'log', limits: [1e-14, 1e3] },
      }),
    [errors, slots],
  )
  const setLogH = useCallback((v: number) => set({ logH: v }), [set])

  return (
    <FigureFrame
      title="Four solvers on three test problems"
      width="fill"
      height="auto"
      controls={
        <>
          <Select
            label="problem"
            value={problem}
            options={(Object.keys(PROBLEMS) as ProblemKey[]).map((k) => ({ value: k, label: PROBLEMS[k].label }))}
            onChange={(v) => set({ problem: v })}
          />
          <NumberField
            label="step size h"
            value={h}
            onChange={(v) => setLogH(Math.log10(v))}
            min={0.005}
            max={0.5}
            log
            format={(v) => formatNumber(v)}
          />
        </>
      }
      readouts={[
        { label: 'steps', value: Math.round(p.T / h) },
        ...runs.map((r, i) => ({
          label: `${METHODS[i]} error`,
          value: Number.isFinite(r.error) ? r.error.toExponential(1) : 'blew up',
        })),
      ]}
      caption="Left: each method's solution with step size $h$ against the exact solution (dashed). Right: the error at the final time for every step size, on log–log axes; the slopes are the orders 1, 2, 4 and 1. Drag the vertical line or use the slider to change $h$. On the stiff problem, the explicit methods blow up once $h$ exceeds their stability limit, while implicit Euler stays stable for every $h$."
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.2} build={buildPaths} />
        <ResponsiveChart
          aspect={1.2}
          build={buildErrors}
          overlay={
            <DraggableLine
              colour={tk.tab4}
              axis="x"
              value={logH}
              onChange={setLogH}
              min={LOG_H[0]}
              max={LOG_H[1]}
              step={0.01}
              label="h"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
