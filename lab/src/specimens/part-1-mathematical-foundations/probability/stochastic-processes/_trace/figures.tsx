/**
 * Specimens of omai-engine's trace module: an algorithm is an init and a step over an explicit state; runAlgorithm runs
 * it under a tracer and a policy (what to record and how often), runFor advances it in time-budgeted slices that resume
 * exactly where they stopped, a run ends with a status (converged, diverged, completed), and checkpoints let seek rebuild
 * the state at any step.
 */
import { uniform } from 'omai-engine/random'
import {
  checkpointEvery,
  iterate,
  metricSeries,
  recorder,
  runAlgorithm,
  runFor,
  seek,
  startRun,
  tracePolicy,
  type Algorithm,
  type Recorder,
  type RunHandle,
  type RunStatus,
  type Slice,
} from 'omai-engine/trace'
import { toFlat } from 'omai-engine/tensor'
import { slot } from '@lab/kit/plot/data'
import { cartesian, contours, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { live, tex } from 'omai-render/maths'
import {
  DraggableLine,
  DraggablePoints,
  Equation,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  Readouts,
  ResponsiveChart,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
  type ReadoutItem,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'

// ---------------------------------------------------------------------------------------------------------------------
// Recording a run: the metrics an algorithm observes, as series over the recorded steps.

/** A recorded run: the recorded steps, one series per metric, how it ended and the steps it took. */
type Recorded = { steps: number[]; series: Record<string, number[]>; status: RunStatus; stepsRun: number }

/** The series of every metric of a recorder's run, on the steps of the first. */
function seriesOf(rec: Recorder, names: readonly string[]): Pick<Recorded, 'steps' | 'series'> {
  const run = rec.run()
  const series: Record<string, number[]> = {}
  let steps: number[] = []
  names.forEach((name, i) => {
    const s = metricSeries(run, name)
    if (i === 0) steps = s.steps
    series[name] = s.values
  })
  return { steps, series }
}

/** Run an algorithm to its end under a recorder (metrics every `every` steps and at the last) and read its series. */
function record<S>(algorithm: Algorithm<S>, maxSteps: number, names: readonly string[], every = 1): Recorded {
  const rec = recorder()
  const r = runAlgorithm(algorithm, { maxSteps, tracer: rec, policy: tracePolicy({ schedule: { every } }) })
  return { ...seriesOf(rec, names), status: r.status, stepsRun: r.steps }
}

/** Positive values only (a log axis cannot show zeros or negatives). */
const positive = (v: number) => (v > 0 && Number.isFinite(v) ? v : Number.NaN)


/**
 * A recorded run as one walk-through: a player over the recorded steps (opening at step 0), an optional picture of the
 * state at the current step, the chosen series against the step with a cursor that can be dragged, and the values at
 * the cursor. The series shown and a log scale are switches.
 */
function TraceView({
  recorded,
  show,
  picture,
  id,
}: {
  recorded: Pick<Recorded, 'steps' | 'series'>
  show: readonly string[]
  picture?: (position: number) => ReactNode
  id: string
}) {
  const t = useTokens()
  const names = Object.keys(recorded.series)
  const [shown, setShown] = useState<readonly string[]>(show)
  const [logY, setLogY] = useState(false)
  const count = Math.max(1, recorded.steps.length)
  const pb = usePlayback(count, { fps: 60 })
  const position = Math.min(pb.frame, count - 1)
  const step = recorded.steps[position] ?? 0
  const last = recorded.steps[count - 1] ?? 1
  const { seek: seekFrame } = pb
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        shown.map((name) =>
          lines([
            {
              name,
              x: recorded.steps,
              y: logY ? (recorded.series[name] ?? []).map(positive) : (recorded.series[name] ?? []),
              colour: slot(t, names.indexOf(name)),
            },
          ]),
        ),
        {
          figure: fig,
          x: { label: 'step', limits: [0, Math.max(1, last)] },
          y: { label: shown.length === 1 ? shown[0] : 'value', scale: logY ? 'log' : 'linear' },
        },
      ),
    [recorded, shown, logY, last, names, t],
  )
  const nearest = (s: number) => {
    let best = 0
    recorded.steps.forEach((v, k) => {
      if (Math.abs(v - s) < Math.abs((recorded.steps[best] ?? 0) - s)) best = k
    })
    return best
  }
  const items: ReadoutItem[] = [
    { label: 'step', value: String(step) },
    ...names.map((name) => ({ label: name, value: formatNumber(recorded.series[name]?.[position] ?? Number.NaN) })),
  ]
  return (
    <div className="flex flex-col gap-2">
      <Player controller={pb} stamp={() => `step ${step} of ${last}`} />
      {picture?.(position)}
      <div className="flex flex-wrap gap-2">
        {names.map((name) => (
          <Toggle
            key={name}
            label={name}
            value={shown.includes(name)}
            onChange={(on) =>
              setShown(on ? names.filter((n) => n === name || shown.includes(n)) : shown.filter((n) => n !== name))
            }
            width="auto"
          />
        ))}
        <Toggle label="log scale" value={logY} onChange={setLogY} width="auto" />
      </div>
      <ResponsiveChart
        aspect={720 / 220}
        narrowAspect={1.6}
        build={build}
        group={id}
        overlay={
          <DraggableLine
            axis="x"
            value={step}
            onChange={(s) => seekFrame(nearest(s))}
            min={0}
            max={last}
            step={1}
            label="step"
          />
        }
      />
      <Readouts items={items} />
    </div>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// Toy algorithms for the specimens, each an omai-engine Algorithm: init and step over an explicit state.

type Vec = [number, number]
type MomentumState = { x: Vec; velocity: Vec; gradient: Vec; loss: number }
const lossAt = (a: Vec, x: Vec) => 0.5 * (a[0] * x[0] ** 2 + a[1] * x[1] ** 2)

/** Heavy-ball gradient descent on f(x) = ½(a₀x₀² + a₁x₁²): converged below 10⁻¹⁰, diverged above 10¹². */
const heavyBall = (a: Vec, x0: Vec, lr: number, momentum: number): Algorithm<MomentumState> => ({
  name: 'heavy-ball',
  config: { a, x0, lr, momentum },
  init: () => ({ x: x0, velocity: [0, 0], gradient: [a[0] * x0[0], a[1] * x0[1]], loss: lossAt(a, x0) }),
  step: (s) => {
    const gradient: Vec = [a[0] * s.x[0], a[1] * s.x[1]]
    const velocity: Vec = [momentum * s.velocity[0] - lr * gradient[0], momentum * s.velocity[1] - lr * gradient[1]]
    const x: Vec = [s.x[0] + velocity[0], s.x[1] + velocity[1]]
    return { x, velocity, gradient, loss: lossAt(a, x) }
  },
  done: (s) => (s.loss < 1e-10 ? 'converged' : !(s.loss < 1e12) ? 'diverged' : undefined),
  observe: (s) => ({
    metrics: {
      loss: s.loss,
      'x₀': s.x[0],
      'x₁': s.x[1],
      'gradient norm': Math.hypot(...s.gradient),
      'velocity₀': s.velocity[0],
      'velocity₁': s.velocity[1],
    },
  }),
})
const MOMENTUM_SERIES = ['loss', 'x₀', 'x₁', 'gradient norm', 'velocity₀', 'velocity₁']

type Walkers = { x: number[] }
const WALKERS = 8
/** Eight independent ±1 random walks; step t draws only from its own key, ctx.key = foldIn(stepsKey, t). */
const walkers: Algorithm<Walkers> = {
  name: 'random-walks',
  config: { count: WALKERS },
  init: () => ({ x: new Array<number>(WALKERS).fill(0) }),
  step: (s, ctx) => {
    const u = toFlat(uniform(ctx.key, [WALKERS]))
    return { x: s.x.map((v, i) => v + ((u[i] ?? 0) < 0.5 ? -1 : 1)) }
  },
  observe: (s) => ({
    metrics: {
      ...Object.fromEntries(s.x.map((v, i) => [`walk ${i + 1}`, v])),
      mean: s.x.reduce((a, b) => a + b, 0) / s.x.length,
      'mean square': s.x.reduce((a, b) => a + b * b, 0) / s.x.length,
    },
  }),
}
const WALK_SERIES = [...Array.from({ length: WALKERS }, (_, i) => `walk ${i + 1}`), 'mean', 'mean square']

type Newton = { x: number; target: number; residual: number }
/** Newton's method for √a (Heron's iteration), converged when the residual x² − a is tiny. */
const heron = (a: number, x0: number): Algorithm<Newton> => ({
  name: 'heron-square-root',
  config: { a, x0 },
  init: () => ({ x: x0, target: a, residual: x0 * x0 - a }),
  step: (s) => {
    const x = 0.5 * (s.x + s.target / s.x)
    return { ...s, x, residual: x * x - s.target }
  },
  done: (s) => (Math.abs(s.residual) < 1e-12 * s.target ? 'converged' : undefined),
  observe: (s) => ({ metrics: { x: s.x, '|residual|': Math.abs(s.residual) } }),
})

type Logistic = { x: number }
/** The logistic map x ← r x(1 − x); its state serialises, so a recorded run keeps checkpoints. */
const logisticMap = (r: number, x0: number): Algorithm<Logistic> => ({
  name: 'logistic-map',
  config: { r, x0 },
  init: () => ({ x: x0 }),
  step: (s) => ({ x: r * s.x * (1 - s.x) }),
  serialise: (s) => s.x,
  deserialise: (j) => ({ x: j as number }),
})

// ---------------------------------------------------------------------------------------------------------------------

/** The quadratic's curvatures: condition number 12. */
const A: Vec = [1, 12]

/** The quadratic's level sets on the drawn window, for the path's backdrop. */
const LEVEL_X = Array.from({ length: 81 }, (_, k) => -5 + k / 8)
const LEVEL_Y = Array.from({ length: 41 }, (_, k) => -2.5 + k / 8)
const LEVEL_Z = LEVEL_Y.map((y) => LEVEL_X.map((x) => 0.5 * (A[0] * x * x + A[1] * y * y)))
const LEVELS = [0.25, 1, 2.5, 5, 10, 20]
const snap = (v: number, step: number) => Number((Math.round(v / step) * step).toFixed(6))

export function MomentumSpecimen() {
  const { values: v, set } = useParams({ lr: 0.05, momentum: 0.8, sx: -4, sy: 1.5 })
  const recorded = useMemo(
    () => record(heavyBall(A, [v.sx, v.sy], v.lr, v.momentum), 400, MOMENTUM_SERIES),
    [v.lr, v.momentum, v.sx, v.sy],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="Heavy-ball descent on ½(x₀² + 12 x₁²)"
      purpose="Momentum carries velocity across steps: it speeds progress along the shallow x₀ direction and overshoots across the steep x₁ one."
      controls={
        <>
          <NumberField label="learning rate η" value={v.lr} onChange={(lr) => set({ lr })} min={0.005} max={0.2} />
          <NumberField
            label="momentum β"
            value={v.momentum}
            onChange={(momentum) => set({ momentum })}
            min={0}
            max={0.98}
          />
        </>
      }
      readouts={[
        { label: 'status', value: recorded.status },
        { label: 'steps run', value: String(recorded.stepsRun) },
      ]}
      caption="Drag the start point on the path chart; play or scrub the steps. The path up to the current step is drawn over the whole path (muted) and the level sets of the quadratic. Set β = 0 for plain gradient descent: it zigzags across the valley and crawls along it."
    >
      <TraceView
        id="trace-momentum"
        recorded={recorded}
        show={['loss', 'x₀']}
        picture={(position) => (
          <PathSoFar
            xs={recorded.series['x₀'] ?? []}
            ys={recorded.series['x₁'] ?? []}
            position={position}
            start={[v.sx, v.sy]}
            onStart={([sx, sy]) => set({ sx: snap(sx, 0.01), sy: snap(sy, 0.01) })}
          />
        )}
      />
    </FigureFrame>
  )
}

/** The iterate's path up to the current recorded step, over the whole path muted, with its start draggable. */
function PathSoFar({
  xs,
  ys,
  position,
  start,
  onStart,
}: {
  xs: number[]
  ys: number[]
  position: number
  start: Vec
  onStart: (p: Vec) => void
}) {
  const t = useTokens()
  const backdrop = useMemo(
    () => contours(LEVEL_Z, { x: LEVEL_X, y: LEVEL_Y, levels: LEVELS, colour: t.muted, width: 1, labels: false }),
    [t],
  )
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          backdrop,
          lines([
            { name: 'whole path', x: xs, y: ys, colour: t.muted, width: 1, opacity: 0.7 },
            { name: 'so far', x: xs.slice(0, position + 1), y: ys.slice(0, position + 1), colour: t.tab0, width: 2 },
          ]),
          points([{ name: 'current', x: [xs[position] ?? 0], y: [ys[position] ?? 0], colour: t.fg, size: 9 }]),
          points([
            {
              x: [start[0]],
              y: [start[1]],
              labels: ['start'],
              symbol: 'none',
              labelOffset: [6, -12],
              labelColour: t.fg,
            },
          ]),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₀', limits: [-5, 5] }, y: { label: 'x₁', limits: [-2.5, 2.5] } },
      ),
    [backdrop, xs, ys, position, start, t],
  )
  return (
    <ResponsiveChart
      aspect={2}
      narrowAspect={1.4}
      build={build}
      overlay={
        <DraggablePoints
          points={[start]}
          onChange={(p) => {
            const q = p[0]
            if (q) onStart([q[0], q[1]])
          }}
          constrain={inBox([-5, 5], [-2.5, 2.5])}
          colour={t.fg}
          labels={['start']}
        />
      }
    />
  )
}

/** A run in time-budgeted slices: its last slice and what it has recorded so far. */
type Sliced = { slice: Slice<Walkers>; recorded: Pick<Recorded, 'steps' | 'series'> }
const WALK_EVERY = 10

export function TimeSlicedSpecimen() {
  const { values: v, set } = useParams({ steps: 2000, seed: 1 })
  const [current, setCurrent] = useState<Sliced | null>(null)
  const [running, setRunning] = useState(false)
  // The latest requested step count, read by the running loop (set by the field, not during render).
  const target = useRef(v.steps)
  // The recorder and run handle of the current seed: slices record into them, and an extension continues them.
  const session = useRef<{ rec: Recorder; run: RunHandle } | null>(null)
  // A new seed restarts, in slices of at most 8 ms that yield to the browser between them; an extension (a raised step
  // count) goes on from the last slice with the same step keys, so it computes only the new steps.
  const extend = useCallback((from: Slice<Walkers> | undefined, seed: number, isCancelled: () => boolean) => {
    const s = session.current
    if (s === null) return
    setRunning(true)
    const loop = (slice: Slice<Walkers> | undefined) => {
      if (isCancelled()) return
      const open =
        slice === undefined
          ? undefined
          : {
              state: slice.state,
              t: slice.t,
              ...(slice.observedAt === undefined ? {} : { observedAt: slice.observedAt }),
            }
      const next = runFor(
        walkers,
        { ms: 8, clock: () => performance.now() },
        { seed, maxSteps: target.current, run: s.run, ...(open === undefined ? {} : { from: open }) },
      )
      setCurrent({ slice: next, recorded: seriesOf(s.rec, WALK_SERIES) })
      if (next.status === undefined) requestAnimationFrame(() => loop(next))
      else setRunning(false)
    }
    loop(from)
  }, [])
  useEffect(() => {
    let cancelled = false
    const rec = recorder()
    session.current = {
      rec,
      run: startRun(rec, {
        name: walkers.name,
        seed: v.seed,
        config: walkers.config,
        policy: tracePolicy({ schedule: { every: WALK_EVERY } }),
      }),
    }
    setCurrent(null)
    extend(undefined, v.seed, () => cancelled)
    return () => {
      cancelled = true
    }
  }, [v.seed, extend])
  // Raising the step count extends the finished run by only the new steps; lowering it keeps what was computed.
  const changeSteps = (steps: number) => {
    set({ steps })
    target.current = steps
    if (!running && current && current.slice.t < steps) extend(current.slice, v.seed, () => false)
  }
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="Eight random walks"
      purpose="A long run is cut into slices that yield to the browser, and a finished run grows by computing only the new steps."
      controls={
        <>
          <NumberField
            label="steps (raising it extends the run)"
            value={v.steps}
            onChange={changeSteps}
            min={500}
            max={20000}
            step={500}
            integer
          />
          <NumberField
            label="seed"
            value={v.seed}
            onChange={(seed) => set({ seed })}
            min={1}
            max={20}
            step={1}
            integer
          />
        </>
      }
      readouts={[{ label: 'computed', value: `${current?.slice.t ?? 0} steps${running ? ' (running)' : ''}` }]}
      caption="Eight independent ±1 walks from 0. The mean square grows like the step count t (each walk's variance is t). Change the seed to restart the time-sliced run; raise the steps and watch 'computed' jump without a restart."
    >
      {current ? (
        <TraceView id="trace-walks" recorded={current.recorded} show={['walk 1', 'walk 2', 'mean square']} />
      ) : (
        <p className="text-xs text-muted-foreground">Starting the first slice…</p>
      )}
    </FigureFrame>
  )
}

export function DivergenceSpecimen() {
  const { values: v, set } = useParams({ lr: 0.175 })
  // Plain gradient descent is stable for lr < 2 / max(a) = 1/6.
  const recorded = useMemo(() => record(heavyBall(A, [-4, 1.5], v.lr, 0), 300, ['loss', 'x₀', 'x₁']), [v.lr])
  const factor = Math.abs(1 - v.lr * A[1])
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="Gradient descent near the stability limit"
      purpose="Each step multiplies the steep coordinate by 1 − η·12; once that factor's size passes 1 the loss grows without bound, and the run ends with the status diverged."
      controls={
        <NumberField
          label="learning rate η (stable below 2/12 ≈ 0.167)"
          value={v.lr}
          onChange={(lr) => set({ lr })}
          min={0.1}
          max={0.2}
          step={0.005}
        />
      }
      readouts={[
        { label: 'status', value: recorded.status },
        { label: 'steps run', value: String(recorded.stepsRun) },
      ]}
      caption="Play to the end: with the default η the factor is above 1, the loss rises geometrically, and the run halts once it passes 10¹² (diverged). Lower η below 1/6 and the same run converges."
    >
      <div className="flex flex-col gap-2">
        <Equation>
          {tex`x_1 \leftarrow (1 - \eta a_1)\, x_1, \quad |1 - ${live(v.lr, { digits: 3 })} \cdot 12| = ${live(factor, { digits: 3, strong: true })}`}
        </Equation>
        <TraceView id="trace-divergence" recorded={recorded} show={['loss']} />
      </div>
    </FigureFrame>
  )
}

export function HeronSpecimen() {
  const recorded = useMemo(() => record(heron(2, 10), 100, ['x', '|residual|']), [])
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="Heron's iteration for √2 from x₀ = 10"
      purpose="A run stops as soon as its algorithm reports done: Newton's iteration for √2 converges in a handful of steps of the 100 allowed."
      readouts={[
        { label: 'status', value: recorded.status },
        { label: 'steps run', value: `${recorded.stepsRun} of 100` },
      ]}
      caption="x ← (x + 2/x)/2. The residual |x² − 2| shrinks quadratically once x is near √2: the digits double each step. Switch on the log scale to see it."
    >
      <TraceView id="trace-heron" recorded={recorded} show={['x', '|residual|']} />
    </FigureFrame>
  )
}

const SEEK_N = 200000
const R_LOGISTIC = 3.9
const SEEK_ALG = logisticMap(R_LOGISTIC, 0.2)

/** A value that follows another after it has stopped changing for `ms` (the window recentres after a drag). */
function useSettled<T>(value: T, ms = 300): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

export function SeekSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ i: 123456 })
  const i = v.i
  // One recorded run of SEEK_N steps that keeps only a checkpoint every 1000 steps (no metrics).
  const stored = useMemo(() => {
    const rec = recorder()
    runAlgorithm(SEEK_ALG, {
      maxSteps: SEEK_N,
      tracer: rec,
      policy: checkpointEvery(1000, tracePolicy({ metrics: false })),
    })
    return rec.run()
  }, [])
  const checkpoints = useMemo(() => stored.events.filter((e) => e.type === 'checkpoint').length, [stored])
  const result = useMemo(() => {
    const t0 = performance.now()
    const fromCheckpoints = seek(SEEK_ALG, stored, i, { seed: 0 })
    const t1 = performance.now()
    const fromScratch = runAlgorithm(SEEK_ALG, { maxSteps: i, seed: 0 }).state
    const t2 = performance.now()
    return { fromCheckpoints, fromScratch, seekMs: t1 - t0, runMs: t2 - t1 }
  }, [i, stored])
  // A window of the logistic map around step i, from the checkpoints; it recentres once i stops moving.
  const centre = useSettled(i)
  const orbit = useMemo(() => {
    const from = Math.max(0, Math.min(centre - 60, SEEK_N - 120))
    const start = seek(SEEK_ALG, stored, from, { seed: 0 })
    // The map's state is x alone, so a run started at x_from continues the orbit exactly.
    const local = Array.from(iterate(logisticMap(R_LOGISTIC, start.x), { maxSteps: 120 }), (s) => s.state.x)
    return { x: local.map((_, k) => k + from), y: local, from }
  }, [centre, stored])
  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'x', x: orbit.x, y: orbit.y, colour: t.tab0, markers: true }])], {
        figure: fig,
        x: { label: 'step', limits: [orbit.from, orbit.from + 120], format: (s) => s.toFixed(0) },
        y: { label: 'x', limits: [0, 1] },
      }),
    [orbit, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The logistic map around step i"
      purpose="seek(i) restarts from the nearest stored checkpoint instead of step 0, and returns exactly what a run of i steps returns, in a fraction of the time."
      controls={
        <NumberField label="step i" value={i} onChange={(n) => set({ i: n })} min={0} max={SEEK_N} step={1} integer />
      }
      readouts={[
        { label: 'seek(i) from checkpoints', value: result.fromCheckpoints.x.toPrecision(12) },
        { label: 'run(i)', value: result.fromScratch.x.toPrecision(12) },
        { label: 'equal', value: String(result.fromCheckpoints.x === result.fromScratch.x) },
        { label: 'seek', value: `${result.seekMs.toFixed(3)} ms` },
        { label: 'run', value: `${result.runMs.toFixed(3)} ms` },
        { label: 'checkpoints', value: String(checkpoints) },
      ]}
      caption="The logistic map x ← 3.9 x(1 − x) is chaotic, so any error would show at once: the two answers agree to every digit. Drag the vertical line to move i within the window (the window recentres once you stop), or type i."
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            axis="x"
            value={i}
            onChange={(n) => set({ i: Math.round(n) })}
            min={orbit.from}
            max={orbit.from + 120}
            step={1}
            label="i"
          />
        }
      />
    </FigureFrame>
  )
}
