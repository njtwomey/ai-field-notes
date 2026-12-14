import { useCallback, useMemo, useState } from 'react'
import { newtonAlgorithm as newtonRoot } from 'omai-engine/numerics/roots'
import { linspace, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, type Range, unionRange } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

type FunctionId = 'logcosh' | 'well' | 'cycle'

type Problem = {
  label: string
  f: (x: number) => number
  d1: (x: number) => number
  d2: (x: number) => number
  range: [number, number]
  start: number
  /** The minimiser that a successful run reaches. */
  minimiser: number
}

const PROBLEMS: Record<FunctionId, Problem> = {
  logcosh: {
    label: '$\\log \\cosh x$',
    f: (x) => Math.log(Math.cosh(x)),
    d1: (x) => Math.tanh(x),
    d2: (x) => 1 / Math.cosh(x) ** 2,
    range: [-3, 3],
    start: 1,
    minimiser: 0,
  },
  well: {
    label: '$x^4/4 - x^2/2 + x/10$',
    f: (x) => x ** 4 / 4 - x ** 2 / 2 + x / 10,
    d1: (x) => x ** 3 - x + 0.1,
    d2: (x) => 3 * x ** 2 - 1,
    range: [-1.8, 1.8],
    start: 0.3,
    minimiser: -1.0466805318046022,
  },
  cycle: {
    label: '$x^4/4 - x^2 + 2x$',
    f: (x) => x ** 4 / 4 - x ** 2 + 2 * x,
    d1: (x) => x ** 3 - 2 * x + 2,
    d2: (x) => 3 * x ** 2 - 2,
    range: [-2.5, 2],
    start: 0,
    minimiser: -1.7692923542386314,
  },
}

const ITERATIONS = 12
const LIMIT = 1e3
/** Floor for |f′| on a log axis once a run has converged to machine precision. */
const FLOOR = 1e-16

/**
 * Pure Newton: the engine's Newton root finder on f′ (with f″ as its derivative), each step x − f′(x)/f″(x), cut at
 * the first iterate that leaves |x| ≤ LIMIT. Damped Newton: backtracking on the Newton direction, or on −f′ where
 * f″ ≤ 0.
 */
function newton(p: Problem, x0: number, damped: boolean) {
  if (!damped) {
    const xs: number[] = []
    for (const { state } of iterate(newtonRoot(p.d1, x0, { fprime: p.d2, tol: 0 }), { maxSteps: ITERATIONS })) {
      xs.push(state.x)
      if (!Number.isFinite(state.x) || Math.abs(state.x) > LIMIT) break
    }
    return xs
  }
  const xs = [x0]
  let x = x0
  for (let k = 0; k < ITERATIONS; k++) {
    const g = p.d1(x)
    const h = p.d2(x)
    let d = h <= 0 ? -g : -g / h
    if (!Number.isFinite(d)) break
    let t = 1
    while (p.f(x + t * d) > p.f(x) + 0.25 * t * g * d && t > 1e-10) t /= 2
    if (t <= 1e-10) d = 0
    x = x + t * d
    xs.push(x)
    if (!Number.isFinite(x) || Math.abs(x) > LIMIT) break
  }
  return xs
}

const FN_IDS = Object.keys(PROBLEMS) as FunctionId[]

/** A range that covers every range shown so far and never shrinks, so the axes hold still while the controls move. */
function useHeld(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** The whole decades around the positive values, for a log axis. */
function decades(values: readonly number[]): Range {
  const [lo, hi] = extentOf(values.filter((v) => v > 0)) ?? [0.1, 1]
  return [10 ** Math.floor(Math.log10(lo)), 10 ** Math.ceil(Math.log10(hi))]
}

export function NewtonExplorer() {
  const tokens = useTokens()
  // Each function keeps its own start x₀, by position in FN_IDS.
  const { values: state, set } = useParams({
    fn: 'logcosh' as FunctionId,
    starts: FN_IDS.map((k) => PROBLEMS[k].start),
    damped: false as boolean,
  })
  const p = PROBLEMS[state.fn]
  const at = FN_IDS.indexOf(state.fn)
  const start = state.starts[at]
  const damped = state.damped
  const setStart = (v: number) => set({ starts: state.starts.map((s, i) => (i === at ? v : s)) })

  const xs = useMemo(() => newton(p, start, damped), [p, start, damped])
  const [lo, hi] = p.range

  const grid = useMemo(() => toFlat(linspace(lo, hi, 241)), [lo, hi])
  const [yMin, yMax] = useMemo(() => {
    const ys = grid.map(p.f)
    const min = Math.min(...ys)
    const max = Math.max(...ys)
    const pad = 0.1 * (max - min)
    return [min - pad, max + pad]
  }, [p, grid])

  const buildF = useCallback(
    (fig: Figure) => {
      const x0 = start
      const f0 = p.f(x0)
      const g0 = p.d1(x0)
      const h0 = p.d2(x0)
      const inRange = xs.filter((x) => x >= lo && x <= hi)
      // The iterates joined in order, as one line broken between steps; it stops at the first step that leaves the window.
      const steps = { x: [] as number[], y: [] as number[] }
      for (let k = 0; k + 1 < xs.length; k++) {
        const a = xs[k]
        const b = xs[k + 1]
        if (a < lo || a > hi || b < lo || b > hi) break
        steps.x.push(a, b, NaN)
        steps.y.push(p.f(a), p.f(b), NaN)
      }
      return cartesian(
        [
          lines([
            { name: '$f$', x: grid, y: grid.map(p.f), colour: tokens.tab0 },
            {
              name: 'quadratic model at start',
              x: grid,
              y: grid.map((x) => f0 + g0 * (x - x0) + 0.5 * h0 * (x - x0) ** 2),
              colour: tokens.tab2,
              dash: 'dashed',
            },
            { ...steps, colour: tokens.muted, width: 1 },
          ]),
          points([{ name: 'iterates', x: inRange, y: inRange.map(p.f), colour: tokens.tab1 }]),
        ],
        { figure: fig, x: { label: '$x$', limits: p.range }, y: { label: '$f(x)$', limits: [yMin, yMax] } },
      )
    },
    [p, lo, hi, xs, start, grid, yMin, yMax, tokens],
  )

  const gradients = useMemo(
    () => xs.map((x) => (Number.isFinite(x) ? Math.max(Math.abs(p.d1(x)), FLOOR) : FLOOR)),
    [xs, p],
  )
  const kRange = useHeld([0, Math.max(1, xs.length - 1)])
  const gRange = useHeld(decades(gradients))
  const buildGradients = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: "$|f'(x_k)|$", x: xs.map((_, k) => k), y: gradients, colour: tokens.tab1 }])], {
        figure: fig,
        x: { label: 'iteration $k$', limits: kRange },
        y: { label: "$|f'(x_k)|$", scale: 'log', limits: gRange },
      }),
    [xs, gradients, kRange, gRange, tokens],
  )

  const last = xs[xs.length - 1]
  const diverged = !Number.isFinite(last) || Math.abs(last) > LIMIT
  const converged = !diverged && Math.abs(p.d1(last)) < 1e-10
  const status = diverged
    ? 'diverged'
    : converged
      ? p.d2(last) > 0
        ? Math.abs(last - p.minimiser) < 1e-6
          ? 'converged to the minimum'
          : 'converged to a local minimum'
        : 'converged to a maximum'
      : 'not converged'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Newton's method in one dimension"
      caption="Left: the function, the quadratic model at the start (dashed) and the Newton iterates joined in order. Drag the vertical line, or use the slider, to move the start. Each pure Newton step jumps to the stationary point of the current quadratic model. Right: $|f'|$ per iteration on a log scale; quadratic convergence shows as a curve that bends sharply downward. Damped Newton halves the step until the function decreases enough, and steps along $-f'$ where the curvature is negative."
      controls={
        <>
          <Select
            label="function"
            value={state.fn}
            options={FN_IDS.map((id) => ({ value: id, label: PROBLEMS[id].label }))}
            onChange={(fn) => set({ fn })}
          />
          <NumberField label="start $x_0$" value={start} onChange={setStart} min={lo} max={hi} step={0.01} />
          <Toggle label="damped (backtracking)" value={damped} onChange={(on) => set({ damped: on })} />
        </>
      }
      readouts={[
        { label: "$f''(x_0)$", value: formatNumber(p.d2(start)) },
        { label: 'last iterate', value: diverged ? '∞' : formatNumber(last) },
        { label: 'outcome', value: status },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          aspect={1.05}
          build={buildF}
          overlay={
            <DraggableLine
              colour={tokens.tab3}
              axis="x"
              value={start}
              onChange={setStart}
              min={lo}
              max={hi}
              step={0.01}
              label="start"
            />
          }
        />
        <ResponsiveChart aspect={1.05} build={buildGradients} />
      </div>
    </FigureFrame>
  )
}
