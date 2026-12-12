/**
 * Optimisation specimens on omai-engine: the test functions of 'omai-engine/datasets' (rosenbrock, himmelblau,
 * rastrigin, quadraticBowl) and the traced methods of 'omai-engine/optim' (gradient descent, the gradient
 * transformations sgd / adagrad / rmsprop / adam through `minimizer`, Newton, the dogleg trust region, BFGS, L-BFGS,
 * conjugate gradients, Nelder–Mead, CMA-ES and proximal gradient), stepped with `iterate`.
 */
import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react'
import { himmelblau, quadraticBowl, rastrigin, rosenbrock, type TestFunction } from 'omai-engine/datasets'
import {
  adagrad,
  adam,
  backtracking,
  bfgsAlgorithm,
  cmaesAlgorithm,
  conjugateGradientAlgorithm,
  doglegStep,
  exactHessian,
  gradientDescentAlgorithm,
  lbfgsAlgorithm,
  minimizer,
  nelderMeadAlgorithm,
  newtonAlgorithm,
  proximalGradientAlgorithm,
  proxL1,
  rmsprop,
  sgd,
  strongWolfe,
  trustRegionAlgorithm,
  type GradientDescentState,
  type NelderMeadState,
} from 'omai-engine/optim'
import { keyFromPath, normal } from 'omai-engine/random'
import { abs, add, matmul, mul, reshape, square, sub, sum, tensor, toFlat, type Value } from 'omai-engine/tensor'
import { iterate, type Algorithm } from 'omai-engine/trace'
import { cartesian, heatmap, lines, points, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Choice,
  ControlPanel,
  DraggablePoints,
  DraggableLine,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  useParams,
  usePlayback,
  useTokens,
  type ReadoutItem,
} from 'omai-render/react'
import type { Tokens } from 'omai-render/theme'

// ---------------------------------------------------------------------------------------------------------------------
// Shared: a run as frames, a test function's surface, and a walk-through of a run over the surface.

/** One step of a run: the iterate, its value and the objective evaluations so far. */
type Frame = { readonly x: readonly number[]; readonly value: number; readonly evaluations: number }
type Box = readonly [readonly [number, number], readonly [number, number]]

/** The states of a traced algorithm, from the start, at most `steps` steps. */
function statesOf<S>(algorithm: Algorithm<S>, steps: number, seed?: number): S[] {
  return Array.from(iterate(algorithm, { maxSteps: steps, ...(seed === undefined ? {} : { seed }) }), (s) => s.state)
}

/** Frames of a vector method (its state has x, value and nfev). */
const vectorFrames = (states: readonly { x: Float64Array; value: number; nfev: number }[]): Frame[] =>
  states.map((s) => ({ x: Array.from(s.x), value: s.value, evaluations: s.nfev }))

/** Frames of a gradient transformation run by `minimizer` (one evaluation per step). */
const minimizerFrames = (states: readonly { params: unknown; value: number }[]): Frame[] =>
  states.map((s, i) => ({ x: Array.from(toFlat(s.params as Value)), value: s.value, evaluations: i + 1 }))

/** log₁₀(1 + f) on an n × n grid over the box (rows along x₁), from one batched call of the test function. */
function surfaceOf(fn: TestFunction, box: Box, n = 90): number[][] {
  const [[x0, x1], [y0, y1]] = box
  const xs = Array.from({ length: n }, (_, i) => x0 + ((x1 - x0) * i) / (n - 1))
  const ys = Array.from({ length: n }, (_, i) => y0 + ((y1 - y0) * i) / (n - 1))
  const v = toFlat(fn.f(tensor(ys.flatMap((y) => xs.flatMap((x) => [x, y])))))
  // A [n², 2] batch: the test functions take a point or rows of points.
  return ys.map((_, r) => xs.map((_, c) => Math.log10(1 + (v[r * n + c] ?? 0))))
}

function surfaceLayer(z: number[][], box: Box): Layer {
  return heatmap(z, { x: [...box[0]], y: [...box[1]], ramp: 'blues', label: 'log₁₀(1 + f)' })
}

/** A value that follows `value` once it has stopped changing for `ms`. */
function useSettled<T>(value: T, ms = 150): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

const clip = (v: number, [lo, hi]: readonly [number, number]) => Math.min(Math.max(v, lo), hi)
const snap = (v: number) => Math.round(v * 100) / 100

/** A series drawn against the step on a log scale (non-positive values dropped). */
type Series = { readonly name: string; readonly values: readonly number[]; readonly colour: string }

function SeriesChart({ series, at, onSeek }: { series: readonly Series[]; at: number; onSeek: (k: number) => void }) {
  const n = Math.max(1, ...series.map((s) => s.values.length))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            series.map((s) => ({
              name: s.name,
              x: s.values.map((_, i) => i),
              y: s.values.map((v) => (v > 0 && Number.isFinite(v) ? v : NaN)),
              colour: s.colour,
            })),
          ),
        ],
        { figure: fig, x: { label: 'step', limits: [0, n - 1] }, y: { label: 'value (log scale)', scale: 'log' } },
      ),
    [series, n],
  )
  return (
    <ResponsiveChart
      aspect={1.2}
      build={build}
      overlay={
        <DraggableLine
          axis="x"
          value={at}
          min={0}
          max={n - 1}
          step={1}
          label="step"
          onChange={(v) => onSeek(Math.round(v))}
        />
      }
    />
  )
}

/**
 * A test function's surface with the path up to the current step, the current iterate, the minima and extra layers;
 * `start` makes the start point draggable.
 */
function SurfaceWithPath({
  surface,
  box,
  frames,
  at,
  minima,
  extra,
  start,
}: {
  surface: Layer
  box: Box
  frames: readonly Frame[]
  at: number
  minima: readonly (readonly number[])[]
  extra?: (t: Tokens) => Layer[]
  start?: { point: readonly [number, number]; onChange: (p: readonly [number, number]) => void }
}) {
  const t = useTokens()
  const build = useCallback(
    (fig: Figure) => {
      const soFar = frames.slice(0, at + 1)
      const here = frames[at]?.x ?? [NaN, NaN]
      return cartesian(
        [
          surface,
          points([
            {
              name: 'minimum',
              x: minima.map((m) => m[0] ?? NaN),
              y: minima.map((m) => m[1] ?? NaN),
              colour: t.fg,
              symbol: 'emptyCircle',
              size: 12,
            },
          ]),
          lines([
            {
              name: 'path',
              x: soFar.map((f) => clip(f.x[0] ?? NaN, box[0])),
              y: soFar.map((f) => clip(f.x[1] ?? NaN, box[1])),
              colour: t.tab1,
            },
          ]),
          ...(extra ? extra(t) : []),
          points([
            {
              name: 'current',
              x: [clip(here[0] ?? NaN, box[0])],
              y: [clip(here[1] ?? NaN, box[1])],
              colour: t.tab1,
              size: 10,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x₀', limits: [...box[0]] },
          y: { label: 'x₁', limits: [...box[1]] },
        },
      )
    },
    [surface, box, frames, at, minima, extra, t],
  )
  return (
    <ResponsiveChart
      square
      build={build}
      overlay={
        start && (
          <DraggablePoints
            points={[[start.point[0], start.point[1]]]}
            labels={['start']}
            colour={t.fg}
            constrain={inBox([...box[0]], [...box[1]])}
            onChange={(pts) => {
              const p = pts[0]
              if (p !== undefined) start.onChange([snap(p[0]), snap(p[1])])
            }}
          />
        )
      }
    />
  )
}

/** A walk-through of one run: the surface beside the side panel (by default the run's series), and a player. */
function useWalk(count: number, reset: unknown) {
  const playback = usePlayback(Math.max(1, count), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [reset, pause, seek])
  return playback
}

function TwoPanels({ left, right }: { left: ReactNode; right: ReactNode }) {
  return (
    <div className="grid gap-4 md:grid-cols-[3fr_2fr]">
      <div className="min-w-0">{left}</div>
      <div className="min-w-0">{right}</div>
    </div>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 1. Optimisers on Rosenbrock.

const ROSEN = rosenbrock()
const ROSEN_BOX: Box = [
  [-2, 2],
  [-1, 3],
]
const ROSEN_START: readonly [number, number] = [-1.2, 1]

type MethodId =
  | 'gradient-descent'
  | 'momentum'
  | 'nesterov'
  | 'adagrad'
  | 'rmsprop'
  | 'adam'
  | 'newton'
  | 'trust-region'
  | 'bfgs'
  | 'lbfgs'
  | 'conjugate-gradient'
  | 'nelder-mead'

/** Each method, with the default step size and suggestions of the first-order ones. */
const METHODS: { value: MethodId; label: string; lr?: readonly [number, number, number] }[] = [
  { value: 'gradient-descent', label: 'gradient descent', lr: [0.001, 0.0001, 0.004] },
  { value: 'momentum', label: 'heavy-ball momentum', lr: [0.0005, 0.0001, 0.002] },
  { value: 'nesterov', label: 'Nesterov', lr: [0.0005, 0.0001, 0.002] },
  { value: 'adagrad', label: 'AdaGrad', lr: [0.3, 0.01, 1] },
  { value: 'rmsprop', label: 'RMSProp', lr: [0.003, 0.0005, 0.03] },
  { value: 'adam', label: 'Adam', lr: [0.02, 0.001, 0.2] },
  { value: 'newton', label: 'damped Newton' },
  { value: 'trust-region', label: 'trust region (dogleg)' },
  { value: 'bfgs', label: 'BFGS' },
  { value: 'lbfgs', label: 'L-BFGS' },
  { value: 'conjugate-gradient', label: 'conjugate gradient (PR+)' },
  { value: 'nelder-mead', label: 'Nelder–Mead' },
]

/** The run of a method from x0 on a test function, as frames. */
function runMethod(method: MethodId, fn: TestFunction, x0: readonly number[], lr: number, steps: number): Frame[] {
  const f = (x: Value) => fn.f(x)
  const transform = (p: unknown) => fn.f(p as Value)
  const start = [...x0]
  switch (method) {
    case 'gradient-descent':
      return vectorFrames(
        statesOf(gradientDescentAlgorithm(f, start, { step: 'fixed', learningRate: lr, gradTol: 0 }), steps),
      )
    case 'momentum':
      return minimizerFrames(
        statesOf(minimizer(transform, tensor(start), sgd({ learningRate: lr, momentum: 0.9 })), steps),
      )
    case 'nesterov':
      return minimizerFrames(
        statesOf(minimizer(transform, tensor(start), sgd({ learningRate: lr, momentum: 0.9, nesterov: true })), steps),
      )
    case 'adagrad':
      return minimizerFrames(statesOf(minimizer(transform, tensor(start), adagrad({ learningRate: lr })), steps))
    case 'rmsprop':
      return minimizerFrames(statesOf(minimizer(transform, tensor(start), rmsprop({ learningRate: lr })), steps))
    case 'adam':
      return minimizerFrames(statesOf(minimizer(transform, tensor(start), adam({ learningRate: lr })), steps))
    case 'newton':
      return vectorFrames(statesOf(newtonAlgorithm(f, start), steps))
    case 'trust-region':
      return vectorFrames(statesOf(trustRegionAlgorithm(f, start, exactHessian(), { subproblem: doglegStep() }), steps))
    case 'bfgs':
      return vectorFrames(statesOf(bfgsAlgorithm(f, start), steps))
    case 'lbfgs':
      return vectorFrames(statesOf(lbfgsAlgorithm(f, start), steps))
    case 'conjugate-gradient':
      return vectorFrames(statesOf(conjugateGradientAlgorithm(f, start), steps))
    case 'nelder-mead':
      return vectorFrames(statesOf(nelderMeadAlgorithm(f, start), steps))
  }
}

export function RosenbrockSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({
    method: 'bfgs' as MethodId,
    lr: 0.001,
    sx: ROSEN_START[0],
    sy: ROSEN_START[1],
  })
  const { method, lr, sx, sy } = values
  const spec = METHODS.find((m) => m.value === method)
  const surface = useMemo(() => surfaceLayer(surfaceOf(ROSEN, ROSEN_BOX), ROSEN_BOX), [])
  // Up to 3000 steps per change: a dragged start recomputes once it rests.
  const start = useSettled(useMemo(() => [sx, sy] as const, [sx, sy]))
  const frames = useMemo(() => runMethod(method, ROSEN, start, lr, 3000), [method, start, lr])
  const playback = useWalk(frames.length, frames)
  const at = Math.min(playback.frame, frames.length - 1)
  const series = useMemo(() => [{ name: 'f(x)', values: frames.map((f) => f.value), colour: t.tab1 }], [frames, t])
  const last = frames[frames.length - 1]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Optimisers on the Rosenbrock function"
      purpose="The Rosenbrock valley is curved, narrow and flat along its floor: first-order methods zigzag or crawl along it, while curvature-aware methods (Newton, BFGS, L-BFGS, trust region) follow it in a few dozen steps."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · method" columns={3}>
            <Select
              label="method"
              value={method}
              options={METHODS.map((m) => ({ value: m.value, label: m.label }))}
              onChange={(v) => {
                const next = METHODS.find((m) => m.value === v)
                set(next?.lr ? { method: v, lr: next.lr[0] } : { method: v })
              }}
            />
            {spec?.lr && (
              <NumberField
                label="step size η"
                value={lr}
                onChange={(v) => set({ lr: v })}
                min={spec.lr[1]}
                max={spec.lr[2]}
                step={spec.lr[1]}
                ladder={[spec.lr[1], spec.lr[0], spec.lr[2]]}
              />
            )}
          </ControlPanel>
          <Player controller={playback} stamp={(k) => `step ${k}`} />
        </div>
      }
      readouts={[
        { label: 'steps', value: String(frames.length - 1) },
        { label: 'f(x) now', value: (frames[at]?.value ?? NaN).toExponential(3) },
        { label: 'evaluations', value: String(last?.evaluations ?? 0) },
      ]}
      caption="f = 100(x₁ − x₀²)² + (1 − x₀)², from (−1.2, 1) by default; the minimum (1, 1) sits at the end of the valley (ringed). Drag the start point; play or scrub the steps to follow the path (drag the marker on the right chart). The right chart is f(x) on a log scale, to compare rates across methods."
    >
      <TwoPanels
        left={
          <SurfaceWithPath
            surface={surface}
            box={ROSEN_BOX}
            frames={frames}
            at={at}
            minima={ROSEN.minimizers}
            start={{ point: [sx, sy], onChange: ([x, y]) => set({ sx: x, sy: y }) }}
          />
        }
        right={<SeriesChart series={series} at={at} onSeek={playback.seek} />}
      />
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. Line-search trials.

type LineSearchKind = 'backtracking' | 'strong-wolfe'
const LINE_SEARCHES: { value: LineSearchKind; label: string }[] = [
  { value: 'backtracking', label: 'backtracking (Armijo)' },
  { value: 'strong-wolfe', label: 'strong Wolfe' },
]

export function LineSearchSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ kind: 'backtracking' as LineSearchKind })
  const { kind } = values
  const surface = useMemo(() => surfaceLayer(surfaceOf(ROSEN, ROSEN_BOX), ROSEN_BOX), [])
  const states = useMemo(
    () =>
      statesOf(
        gradientDescentAlgorithm((x: Value) => ROSEN.f(x), [...ROSEN_START], {
          lineSearch: kind === 'backtracking' ? backtracking() : strongWolfe(),
          gradTol: 0,
        }),
        200,
      ),
    [kind],
  )
  const frames = useMemo(() => vectorFrames(states), [states])
  const playback = useWalk(frames.length, states)
  const at = Math.min(playback.frame, frames.length - 1)
  const state: GradientDescentState | undefined = states[at]
  const previous = at > 0 ? states[at - 1] : undefined
  // The trials of the step that produced this state, as points x − α∇f of the previous iterate.
  const trials = useMemo(() => {
    const ls = state?.lineSearch
    if (!ls || !previous) return null
    const x = previous.x
    const g = previous.grad
    const at2 = (a: number) => [(x[0] ?? 0) - a * (g[0] ?? 0), (x[1] ?? 0) - a * (g[1] ?? 0)]
    const alphaMax = Math.max(...ls.trials.map((q) => q.alpha)) * 1.15
    const alphas = Array.from({ length: 120 }, (_, i) => (alphaMax * i) / 119)
    const phi = Array.from(toFlat(ROSEN.f(tensor(alphas.flatMap(at2)))))
    // The initial slope φ'(0) = −‖∇f‖² along p = −∇f.
    const slope = -((g[0] ?? 0) ** 2 + (g[1] ?? 0) ** 2)
    return {
      points: ls.trials.map((q) => at2(q.alpha)),
      alphas,
      phi,
      armijo: alphas.map((a) => previous.value + 1e-4 * a * slope),
      trials: ls.trials,
      accepted: { alpha: ls.alpha, value: ls.value },
    }
  }, [state, previous])
  const extra = useCallback(
    (tk: Tokens): Layer[] =>
      trials && trials.points.length > 0
        ? [
            points([
              {
                name: 'trials',
                x: trials.points.map((p) => p[0] ?? NaN),
                y: trials.points.map((p) => p[1] ?? NaN),
                colour: tk.tab2,
                size: 7,
              },
            ]),
          ]
        : [],
    [trials],
  )
  const profile = useCallback(
    (fig: Figure) =>
      cartesian(
        trials
          ? [
              lines([
                { name: 'φ(α)', x: trials.alphas, y: trials.phi, colour: t.tab0 },
                { name: 'Armijo line', x: trials.alphas, y: trials.armijo, colour: t.tab3, dash: 'dashed' },
              ]),
              points([
                {
                  name: 'trials',
                  x: trials.trials.map((q) => q.alpha),
                  y: trials.trials.map((q) => q.value),
                  colour: t.tab2,
                  size: 8,
                },
                { name: 'accepted', x: [trials.accepted.alpha], y: [trials.accepted.value], colour: t.fg, size: 10 },
              ]),
            ]
          : [lines([{ x: [0, 1], y: [NaN, NaN] }])],
        {
          figure: fig,
          title: trials ? undefined : 'step 0: no line search yet',
          x: { label: 'α' },
          y: { label: 'f(x − α∇f)' },
        },
      ),
    [trials, t],
  )
  const readouts: ReadoutItem[] = [
    { label: 'f(x)', value: (frames[at]?.value ?? NaN).toExponential(3) },
    { label: 'step α', value: state ? state.alpha.toExponential(3) : '—' },
    { label: 'trials this step', value: String(state?.lineSearch?.trials.length ?? 0) },
  ]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Line-search trials along −∇f"
      purpose="A line search tries step lengths along −∇f until one decreases f enough (Armijo) or also flattens the slope (strong Wolfe)."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel columns={1}>
            <Choice label="line search" value={kind} options={LINE_SEARCHES} onChange={(v) => set({ kind: v })} />
          </ControlPanel>
          <Player controller={playback} stamp={(k) => `step ${k}`} />
        </div>
      }
      readouts={readouts}
      caption="Gradient descent with a line search on the Rosenbrock function, from (−1.2, 1). Step through: the left chart is the surface with each step's trials; the right chart is φ(α) = f(x − α∇f) for the step that produced the current state, with the Armijo line f(x) + c₁α∇fᵀp and every trial the search evaluated; the accepted trial is in ink. omai-engine's gradient descent starts each search from twice the last accepted step."
    >
      <TwoPanels
        left={
          <SurfaceWithPath
            surface={surface}
            box={ROSEN_BOX}
            frames={frames}
            at={at}
            minima={ROSEN.minimizers}
            extra={extra}
          />
        }
        right={<ResponsiveChart aspect={1.2} build={profile} />}
      />
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. L-BFGS against gradient descent.

type Problem = 'bowl-50' | 'rosenbrock-2' | 'rosenbrock-10'
const PROBLEMS: { value: Problem; label: string }[] = [
  { value: 'bowl-50', label: 'quadratic bowl, n = 50' },
  { value: 'rosenbrock-2', label: 'Rosenbrock, n = 2' },
  { value: 'rosenbrock-10', label: 'Rosenbrock, n = 10' },
]
type XAxis = 'evaluations' | 'steps'
const X_AXES: { value: XAxis; label: string }[] = [
  { value: 'evaluations', label: 'evaluations' },
  { value: 'steps', label: 'steps' },
]

export function ConvergenceComparisonSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({
    problem: 'bowl-50' as Problem,
    logKappa: 2,
    memory: 5,
    axis: 'evaluations' as XAxis,
  })
  const { problem, logKappa, memory, axis } = values
  const setup = useMemo(() => {
    if (problem === 'rosenbrock-2') return { fn: rosenbrock(), x0: [-1.2, 1] }
    if (problem === 'rosenbrock-10')
      return { fn: rosenbrock(10), x0: Array.from({ length: 10 }, (_, i) => (i % 2 === 0 ? -1.2 : 1)) }
    return { fn: quadraticBowl({ dim: 50, condition: 10 ** logKappa }), x0: new Array<number>(50).fill(1) }
  }, [problem, logKappa])
  const runs = useMemo(() => {
    const { fn, x0 } = setup
    const f = (x: Value) => fn.f(x)
    // Gradient descent with the classical step 1/L for the bowl (L = κ), or a stable step on Rosenbrock.
    const lr = problem === 'bowl-50' ? 1 / 10 ** logKappa : 0.0008
    const steps = 2000
    const all: [string, Frame[], string][] = [
      [
        'gradient descent',
        vectorFrames(statesOf(gradientDescentAlgorithm(f, x0, { step: 'fixed', learningRate: lr, gradTol: 0 }), steps)),
        t.tab0,
      ],
      [
        'Nesterov',
        minimizerFrames(
          statesOf(
            minimizer((p) => fn.f(p as Value), tensor(x0), sgd({ learningRate: lr, momentum: 0.9, nesterov: true })),
            steps,
          ),
        ),
        t.tab1,
      ],
      ['conjugate gradient', vectorFrames(statesOf(conjugateGradientAlgorithm(f, x0), steps)), t.tab2],
      [`L-BFGS (m = ${memory})`, vectorFrames(statesOf(lbfgsAlgorithm(f, x0, { memory }), steps)), t.tab3],
      ['BFGS', vectorFrames(statesOf(bfgsAlgorithm(f, x0), steps)), t.tab4],
      ['damped Newton', vectorFrames(statesOf(newtonAlgorithm(f, x0), steps)), t.tab5],
    ]
    return all.map(([name, frames, colour]) => ({ name, frames, colour }))
  }, [setup, problem, logKappa, memory, t])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            runs.map(({ name, frames, colour }) => ({
              name,
              colour,
              x: frames.map((fr, i) => (axis === 'steps' ? i : fr.evaluations)),
              y: frames.map((fr) => Math.max(fr.value - setup.fn.minimum, 1e-16)),
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: axis, ...(axis === 'evaluations' ? { scale: 'log' as const } : {}) },
          y: { label: 'f(x) − f*', scale: 'log' },
        },
      ),
    [runs, axis, setup],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="L-BFGS against gradient descent"
      purpose="On an ill-conditioned problem gradient descent's error shrinks by (κ − 1)/(κ + 1) per step, while conjugate gradient and L-BFGS use curvature from past steps and need far fewer evaluations; Newton solves a quadratic in one step."
      controls={
        <ControlPanel columns={4}>
          <Select label="problem" value={problem} options={PROBLEMS} onChange={(v) => set({ problem: v })} />
          {problem === 'bowl-50' && (
            <NumberField
              label="log₁₀ condition number κ"
              value={logKappa}
              onChange={(v) => set({ logKappa: v })}
              min={0}
              max={5}
              step={0.5}
            />
          )}
          <NumberField
            label="L-BFGS memory m"
            value={memory}
            onChange={(v) => set({ memory: v })}
            min={1}
            max={20}
            integer
          />
          <Choice label="x axis" value={axis} options={X_AXES} onChange={(v) => set({ axis: v })} />
        </ControlPanel>
      }
      readouts={runs.map(({ name, frames }) => ({ label: name, value: `${frames.length - 1} steps` }))}
      caption="f(x) − f* on a log scale (floored at 10⁻¹⁶), each method from the same start (all ones on the bowl, (−1.2, 1, …) on Rosenbrock) for at most 2000 steps. Raise κ on the bowl: gradient descent and Nesterov slow down sharply, conjugate gradient and L-BFGS far less. A larger L-BFGS memory approaches BFGS."
    >
      <ResponsiveChart aspect={720 / 280} build={build} />
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 4. Nelder–Mead on Himmelblau.

const HIMMELBLAU = himmelblau()
const HIMMELBLAU_BOX: Box = [
  [-5, 5],
  [-5, 5],
]

export function NelderMeadSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ sx: -1, sy: -1 })
  const { sx, sy } = values
  const surface = useMemo(() => surfaceLayer(surfaceOf(HIMMELBLAU, HIMMELBLAU_BOX), HIMMELBLAU_BOX), [])
  const start = useSettled(useMemo(() => [sx, sy] as const, [sx, sy]))
  // Zero tolerances: the run goes on until the step cap or until the simplex collapses exactly.
  const states: NelderMeadState[] = useMemo(
    () =>
      statesOf(
        nelderMeadAlgorithm((x: Value) => HIMMELBLAU.f(x), [...start], { xatol: 0, fatol: 0, maxEvaluations: 20000 }),
        200,
      ),
    [start],
  )
  const frames = useMemo(() => vectorFrames(states), [states])
  const playback = useWalk(frames.length, states)
  const at = Math.min(playback.frame, frames.length - 1)
  const state = states[at]
  const extra = useCallback(
    (tk: Tokens): Layer[] => {
      const v = state?.simplex ?? []
      const ring = [...v, v[0]].filter((p): p is Float64Array => p !== undefined)
      return [
        lines([
          {
            name: `simplex (${state?.operation ?? ''})`,
            x: ring.map((p) => p[0] ?? NaN),
            y: ring.map((p) => p[1] ?? NaN),
            colour: tk.tab3,
            width: 2,
          },
        ]),
      ]
    },
    [state],
  )
  const series = useMemo(
    () => [
      { name: 'best f', values: states.map((s) => s.value), colour: t.tab1 },
      { name: 'simplex size', values: states.map((s) => s.step), colour: t.tab3 },
    ],
    [states, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Nelder–Mead on Himmelblau's function"
      purpose="Nelder–Mead needs only function values: a triangle reflects, expands, contracts or shrinks towards lower f, and which of Himmelblau's four minima it reaches depends on the start."
      playback={playback}
      controls={<Player controller={playback} stamp={(k) => `step ${k}`} />}
      readouts={[
        { label: 'operation', value: state?.operation ?? '—' },
        { label: 'best f', value: (state?.value ?? NaN).toExponential(3) },
        { label: 'evaluations', value: String(state?.nfev ?? 0) },
      ]}
      caption="Drag the start point to another quadrant and the simplex settles in another minimum (the four minima are ringed). Step through to watch the simplex (the triangle); the readout names each step's operation."
    >
      <TwoPanels
        left={
          <SurfaceWithPath
            surface={surface}
            box={HIMMELBLAU_BOX}
            frames={frames}
            at={at}
            minima={HIMMELBLAU.minimizers}
            extra={extra}
            start={{ point: [sx, sy], onChange: ([x, y]) => set({ sx: x, sy: y }) }}
          />
        }
        right={<SeriesChart series={series} at={at} onSeek={playback.seek} />}
      />
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 5. CMA-ES on Rastrigin.

const RASTRIGIN = rastrigin()
const RASTRIGIN_BOX: Box = [
  [-5.12, 5.12],
  [-5.12, 5.12],
]

export function CmaEsSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ sigma: 2, seed: 1 })
  const { sigma, seed } = values
  const surface = useMemo(() => surfaceLayer(surfaceOf(RASTRIGIN, RASTRIGIN_BOX, 120), RASTRIGIN_BOX), [])
  const states = useMemo(
    () =>
      statesOf(
        cmaesAlgorithm((x: Value) => RASTRIGIN.f(x), [3, 3], { sigma0: sigma, popSize: 12 }),
        150,
        seed,
      ),
    [sigma, seed],
  )
  // The path follows the mean; the readouts and the series show the best value so far.
  const frames = useMemo(
    () => states.map((s) => ({ x: Array.from(s.mean), value: s.value, evaluations: s.nfev })),
    [states],
  )
  const playback = useWalk(frames.length, states)
  const at = Math.min(playback.frame, frames.length - 1)
  const state = states[at]
  const extra = useCallback(
    (tk: Tokens): Layer[] => {
      const p = state?.population ?? new Float64Array(0)
      if (p.length === 0) return []
      return [
        points([
          {
            name: 'population',
            x: Array.from(p).filter((_, i) => i % 2 === 0),
            y: Array.from(p).filter((_, i) => i % 2 === 1),
            colour: tk.tab2,
            size: 6,
          },
        ]),
      ]
    },
    [state],
  )
  const series = useMemo(
    () => [
      { name: 'best f', values: states.map((s) => s.value), colour: t.tab1 },
      { name: 'step size σ', values: states.map((s) => s.sigma), colour: t.tab3 },
    ],
    [states, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="CMA-ES on the Rastrigin function"
      purpose="CMA-ES samples a population from N(m, σ²C), moves the mean towards the best half and adapts C and σ; a large initial σ sees past the local minima, a small one is trapped by the nearest."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel columns={2}>
            <NumberField
              label="initial σ"
              value={sigma}
              onChange={(v) => set({ sigma: v })}
              min={0.1}
              max={4}
              step={0.1}
              ladder={[0.3, 1, 2, 4]}
            />
            <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={30} integer />
          </ControlPanel>
          <Player controller={playback} stamp={(k) => `generation ${k}`} />
        </div>
      }
      readouts={[
        { label: 'best f', value: (state?.value ?? NaN).toExponential(3) },
        { label: 'σ', value: (state?.sigma ?? NaN).toPrecision(3) },
        { label: 'generations', value: String(frames.length - 1) },
      ]}
      caption="Each generation samples 12 points (dots) around the mean, whose path is drawn. Step through from generation 0; with a small initial σ the run can stall in a local minimum near the start (3, 3). The run stops early once the population's values agree."
    >
      <TwoPanels
        left={
          <SurfaceWithPath
            surface={surface}
            box={RASTRIGIN_BOX}
            frames={frames}
            at={at}
            minima={RASTRIGIN.minimizers}
            extra={extra}
          />
        }
        right={<SeriesChart series={series} at={at} onSeek={playback.seek} />}
      />
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 6. ISTA against FISTA on a lasso problem.

/** Least squares ½‖Ax − b‖² with A 40 × 20 Gaussian and a sparse truth (3 − j/5 at every fifth coordinate). */
const LASSO = (() => {
  const A = normal(keyFromPath(0, 'optim-lasso', 0), [40, 20])
  const truth = tensor(Array.from({ length: 20 }, (_, j) => (j % 5 === 0 ? 3 - j / 5 : 0)))
  const b = add(matmul(A, reshape(truth, [20, 1])), mul(normal(keyFromPath(0, 'optim-lasso', 1), [40, 1]), 0.1))
  return {
    f: (x: Value) => mul(sum(square(sub(matmul(A, reshape(x, [20, 1])), b))), 0.5),
    x0: new Array<number>(20).fill(0),
  }
})()

export function ProximalSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ logLambda: -0.5 })
  const lambda = 10 ** values.logLambda
  const runs = useMemo(() => {
    const options = { g: (x: Value) => mul(sum(abs(x)), lambda), tol: 0 }
    const prox = (x: Value, step: number) => proxL1(x, step * lambda)
    const a = statesOf(proximalGradientAlgorithm(LASSO.f, prox, LASSO.x0, options), 400)
    const b = statesOf(proximalGradientAlgorithm(LASSO.f, prox, LASSO.x0, { ...options, accelerate: true }), 400)
    const best = Math.min(...a.map((s) => s.value), ...b.map((s) => s.value))
    return { a, b, best }
  }, [lambda])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            (
              [
                ['ISTA', runs.a, t.tab0],
                ['FISTA', runs.b, t.tab1],
              ] as const
            ).map(([name, states, colour]) => ({
              name,
              colour,
              x: states.map((_, i) => i),
              y: states.map((s) => Math.max(s.value - runs.best, 1e-14)),
            })),
          ),
        ],
        { figure: fig, x: { label: 'step k' }, y: { label: 'F(x_k) − F*', scale: 'log' } },
      ),
    [runs, t],
  )
  const last = runs.b[runs.b.length - 1]
  const nonzero = last ? Array.from(last.x).filter((v) => v !== 0).length : 0
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="ISTA against FISTA on a lasso"
      purpose="Proximal gradient takes a gradient step on the smooth part and soft-thresholds for the L1 part; Nesterov's momentum (FISTA) improves the worst-case rate from O(1/k) to O(1/k²)."
      controls={
        <ControlPanel columns={1}>
          <NumberField
            label="λ"
            value={lambda}
            onChange={(v) => set({ logLambda: Math.min(1.5, Math.max(-2, Math.log10(v))) })}
            min={10 ** -2}
            max={10 ** 1.5}
            log
            format={(v) => v.toPrecision(3)}
          />
        </ControlPanel>
      }
      readouts={[{ label: 'non-zero coefficients (FISTA)', value: `${nonzero} of 20` }]}
      caption="F(x) = ½‖Ax − b‖² + λ‖x‖₁ minus the best value found, on a log scale; A is 40 × 20 Gaussian and the truth has 3 non-zero coefficients. omai-engine's proximal gradient with backtracking, without (ISTA) and with Nesterov acceleration (FISTA). Raise λ and more coefficients are thresholded to exactly zero; once the support is found both converge linearly, and on this well-conditioned problem FISTA's momentum can overshoot (ripples) rather than gain."
    >
      <ResponsiveChart aspect={720 / 280} build={build} />
    </FigureFrame>
  )
}
