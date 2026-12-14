import { useCallback, useMemo } from 'react'
import { bisect, newtonAlgorithm, secant as secantMethod } from 'omai-engine/numerics/roots'
import { linspace, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { cartesian, type Curve, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  onGrid,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'

type FnId = 'sqrt2' | 'cosx' | 'double'

type Problem = {
  label: string
  f: (x: number) => number
  df: (x: number) => number
  root: number
  /** Sign-changing bracket for bisection, or null when the root has no sign change. */
  bracket: [number, number] | null
  view: [number, number]
  x0: number
}

const PROBLEMS: Record<FnId, Problem> = {
  sqrt2: {
    label: 'x² − 2',
    f: (x) => x * x - 2,
    df: (x) => 2 * x,
    root: Math.SQRT2,
    bracket: [0, 2],
    view: [0.2, 3],
    x0: 2.5,
  },
  cosx: {
    label: 'cos x − x',
    f: (x) => Math.cos(x) - x,
    df: (x) => -Math.sin(x) - 1,
    root: 0.7390851332151607,
    bracket: [0, 1],
    view: [-1, 3],
    x0: 2.5,
  },
  double: {
    label: '(x − 1)²(x + 2)',
    f: (x) => (x - 1) ** 2 * (x + 2),
    df: (x) => 2 * (x - 1) * (x + 2) + (x - 1) ** 2,
    root: 1,
    bracket: null,
    view: [0.2, 3],
    x0: 2.5,
  },
}

const ITERS = 14
const FLOOR = 1e-17
const STEPS = Array.from({ length: ITERS + 1 }, (_, k) => k)

/** Newton's iterates x₀, x₁, …: the engine's steppable Newton method, run for ITERS steps with no stopping tolerance. */
function newton(p: Problem, x0: number): number[] {
  return Array.from(iterate(newtonAlgorithm(p.f, x0, { fprime: p.df, tol: 0 }), { maxSteps: ITERS }), (s) => s.state.x)
}

/** The secant iterates from x₀ and x₀ + 0.1: the points where the engine's secant method evaluated f. */
function secant(p: Problem, x0: number): number[] {
  return secantMethod(p.f, x0, x0 + 0.1, { tol: 0, maxIterations: ITERS }).history.map((h) => h.x)
}

/** The bisection midpoints: the engine's evaluations after the two ends of the bracket. */
function bisection(p: Problem): number[] {
  if (!p.bracket) return []
  return bisect(p.f, p.bracket[0], p.bracket[1], { xtol: 0, rtol: 0, maxIterations: ITERS + 1 })
    .history.slice(2)
    .map((h) => h.x)
}

const errors = (xs: number[], root: number) => xs.map((x) => Math.max(FLOOR, Math.abs(x - root)))

const FN_IDS = Object.keys(PROBLEMS) as FnId[]

/** Newton, secant and bisection on the same equation: the Newton path on f, and the error of each method per step. */
export function RootFindingRace() {
  // Each equation keeps its own start x₀, by position in FN_IDS.
  const { values: state, set } = useParams({ fn: 'sqrt2' as FnId, x0s: FN_IDS.map((k) => PROBLEMS[k].x0) })
  const tk = useTokens()
  const p = PROBLEMS[state.fn]
  const at = FN_IDS.indexOf(state.fn)
  const x0 = state.x0s[at]
  const keepX0 = useMemo(() => chain(onGrid(0.01, 1), inBox(p.view, [0, 0])), [p])

  const runs = useMemo(() => ({ newton: newton(p, x0), secant: secant(p, x0), bisection: bisection(p) }), [p, x0])

  const errorCurves = useMemo((): Curve[] => {
    const s: Curve[] = [
      { name: 'Newton', x: STEPS.slice(0, runs.newton.length), y: errors(runs.newton, p.root), colour: tk.tab0 },
      { name: 'secant', x: STEPS.slice(0, runs.secant.length), y: errors(runs.secant, p.root), colour: tk.tab1 },
    ]
    if (runs.bisection.length) {
      s.push({
        name: 'bisection',
        x: STEPS.slice(0, runs.bisection.length),
        y: errors(runs.bisection, p.root),
        colour: tk.tab2,
      })
    }
    return s
  }, [runs, p, tk])

  const grid = useMemo(() => toFlat(linspace(p.view[0], p.view[1], 200)), [p])
  // Tangent steps: from (x_k, f(x_k)) down the tangent to (x_{k+1}, 0), for the first few iterates, as one broken line.
  const tangents = useMemo(() => {
    const t = { x: [] as number[], y: [] as number[] }
    runs.newton.slice(0, 4).forEach((x, k) => {
      if (k + 1 >= runs.newton.length) return
      t.x.push(x, x, NaN, x, runs.newton[k + 1], NaN)
      t.y.push(0, p.f(x), NaN, p.f(x), 0, NaN)
    })
    return t
  }, [runs.newton, p])

  const buildF = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'f(x)', x: grid, y: grid.map(p.f), colour: tk.fg },
            { name: '__tangents', ...tangents, colour: tk.fg, width: 1, opacity: 0.6 },
          ]),
          points([
            {
              name: 'Newton iterates',
              x: runs.newton.slice(0, 5),
              y: runs.newton.slice(0, 5).map(() => 0),
              colour: tk.tab0,
            },
            { x: [x0], y: [0], labels: ['x₀'], symbol: 'none', labelOffset: [6, -12] },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: p.view }, y: { label: 'f(x)' } },
      ),
    [grid, p, tangents, runs.newton, x0, tk],
  )
  const buildErrors = useCallback(
    (fig: Figure) =>
      cartesian([lines(errorCurves)], {
        figure: fig,
        x: { label: 'step k', limits: [0, ITERS] },
        y: { label: '|xₖ − x*|', scale: 'log', limits: [FLOOR, 10] },
      }),
    [errorCurves],
  )

  const last = runs.newton.at(-1) ?? NaN
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Newton, secant and bisection"
      controls={
        <Select
          label="equation f(x) = 0"
          value={state.fn}
          options={FN_IDS.map((k) => ({ value: k, label: PROBLEMS[k].label }))}
          onChange={(fn) => set({ fn })}
        />
      }
      caption="Left: $f$ with Newton's tangent steps from the start $x_0$; drag $x_0$ along the axis. Right: the error $|x_k - x^*|$ after each step, on a log scale. Bisection halves its error each step. Newton's error is squared near a simple root, doubling the correct digits; the secant method is in between. At the double root of $(x - 1)^2(x + 2)$ Newton only halves the error, and bisection cannot start because $f$ does not change sign."
      readouts={[
        { label: 'root x*', value: p.root.toPrecision(16) },
        { label: `Newton after ${runs.newton.length - 1} steps`, value: last.toPrecision(16) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          aspect={1.15}
          build={buildF}
          overlay={
            <DraggablePoints
              points={[[x0, 0]]}
              onChange={([[x]]) => set({ x0s: state.x0s.map((v, i) => (i === at ? x : v)) })}
              constrain={keepX0}
              colour={tk.tab3}
              labels={['x₀']}
            />
          }
        />
        <ResponsiveChart aspect={1.15} build={buildErrors} />
      </div>
    </FigureFrame>
  )
}
