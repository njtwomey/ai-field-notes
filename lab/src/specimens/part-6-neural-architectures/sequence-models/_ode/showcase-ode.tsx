/**
 * The neural ODE family trained in the page's worker (`ode-run.ts`, composed from omai-engine's ODE blocks, CNF,
 * GRU cell, solvers and optimisers): the flow of a learned field for classification and regression, a continuous
 * normalising flow, and a latent ODE, each with its training figure. Presets set the controls; Train runs them.
 */
import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react'
import {
  cartesian,
  contours,
  heatmap,
  lines,
  points,
  vectorField,
  type FieldArrow,
  type Layer,
  type PointSet,
} from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
  Choice,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { TrainBar, useWorkerRun } from '../../_shared/worker-run'
import { arrows, at, rows, thin, trails, typicalLength, type Polyline } from './geometry'
import type { CnfRun, LatentRun, OdeRun, Result } from './ode-run'
import {
  CLASS_DATA,
  DEFAULTS,
  DENSITY_DATA,
  GRADIENTS,
  LATENT_DATA,
  MODELS,
  PRESETS,
  SOLVERS,
  TASKS,
  type Settings,
} from './settings'

type Tok = ReturnType<typeof useTokens>
const tab = (t: Tok, k: number) => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k % 8] ?? t.fg
const f3 = (v: number | undefined) =>
  v !== undefined && Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—'
const meanOf = (a: readonly number[] | undefined) =>
  a && a.length > 0 ? a.reduce((s, v) => s + v, 0) / a.length : Number.NaN
const createWorker = () => new Worker(new URL('./ode.worker.ts', import.meta.url), { type: 'module' })
const supervised = (s: Settings) => s.task === 'classification' || s.task === 'regression'
const AUGMENTS: readonly { value: number; label: string }[] = [
  { value: 1, label: '1' },
  { value: 2, label: '2' },
]
const ESTIMATORS: readonly { value: Settings['estimator']; label: string }[] = [
  { value: 'exact', label: 'exact trace (2 vjps)' },
  { value: 'hutchinson', label: 'Hutchinson (1 vjp)' },
]
const PROBES: readonly { value: Settings['probe']; label: string }[] = [
  { value: 'rademacher', label: 'Rademacher' },
  { value: 'gaussian', label: 'Gaussian' },
]
const PRESET_OPTIONS = [
  { value: '', label: 'choose…' },
  ...Object.entries(PRESETS).map(([value, p]) => ({ value, label: p.label })),
]
const TITLE = 'The flow'
const PURPOSE =
  'A network that is the flow of a learned vector field: trajectories cannot cross, extra dimensions let them pass, the solver and the gradient method trade work, memory and accuracy, and the same flow transports a density.'

/** Points split by group, one coloured set per group. */
function byGroup(t: Tok, p: Polyline, group: readonly number[], names: readonly string[], size = 5): PointSet[] {
  return names.map((name, k) => {
    const idx = group.flatMap((g, i) => (g === k ? [i] : []))
    return {
      name,
      x: idx.map((i) => p.x[i] ?? Number.NaN),
      y: idx.map((i) => p.y[i] ?? Number.NaN),
      colour: tab(t, k),
      size,
    }
  })
}

/** Layers that are present: an empty point or line layer is left out. */
const present = (layers: readonly (Layer | null | false)[]): Layer[] => layers.filter((l): l is Layer => Boolean(l))

/** The checkpoint shown: picked per run, the latest by default. */
function useCheckpoint<C extends { step: number }>(shots: readonly C[]) {
  const [picked, setPicked] = useState<{ shots: readonly C[]; index: number } | null>(null)
  const last = Math.max(0, shots.length - 1)
  const index = Math.min(picked && picked.shots === shots ? picked.index : last, last)
  const pick = (k: number) => setPicked({ shots, index: Math.max(0, Math.min(last, Math.round(k))) })
  const pickStep = (step: number) => {
    let best = 0
    shots.forEach((c, i) => {
      if (Math.abs(c.step - step) < Math.abs((shots[best]?.step ?? 0) - step)) best = i
    })
    pick(best)
  }
  return { shot: shots[index], index, pick, pickStep }
}

/** A player over a run's frame times, opening at t = 0 for each run. */
function useTimePlayer(run: unknown, frames: number) {
  const playback = usePlayback(Math.max(1, frames), { fps: 10 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  return { playback, frame: Math.min(playback.frame, Math.max(0, frames - 1)) }
}

/** The view controls under the shared ones: which checkpoint's model, and time. */
function ViewControls({
  shared,
  shots,
  index,
  pick,
  playback,
  times,
}: {
  shared: ReactNode
  shots: readonly { step: number }[]
  index: number
  pick: (i: number) => void
  playback: ReturnType<typeof usePlayback>
  times: readonly number[]
}) {
  return (
    <div className="flex w-full flex-col gap-3">
      {shared}
      <ControlPanel title="model and time" columns={2}>
        <NumberField
          label={`model shown: checkpoint (iteration ${shots[index]?.step ?? 0})`}
          value={index}
          onChange={pick}
          min={0}
          max={Math.max(0, shots.length - 1)}
          step={1}
          integer
        />
      </ControlPanel>
      <Player controller={playback} stamp={(i) => `t = ${f3(times[i] ?? 0)}`} />
    </div>
  )
}

// ── The training figure ─────────────────────────────────────────────────────────────────────────────────────────

/** The loss, the work per iteration and a diagnostic panel; the iteration marker picks the model shown above. */
function TrainingFigure({
  steps,
  loss,
  lossLabel,
  nfeForward,
  nfeBackward,
  step,
  onPick,
  extra,
}: {
  steps: number
  loss: readonly number[]
  lossLabel: string
  nfeForward: readonly number[]
  nfeBackward: readonly number[]
  step: number
  onPick: (step: number) => void
  extra: { title: string; y: { label: string; scale?: 'log' }; layers: Layer[] }
}) {
  const t = useTokens()
  const x = { label: 'iteration', limits: [0, Math.max(1, steps)] as [number, number] }
  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian(loss.length > 0 ? [lines([{ name: lossLabel, ...thin(loss), colour: t.tab2 }])] : [], {
        figure: fig,
        title: 'training loss (minibatch)',
        legend: false,
        x,
        y: { label: lossLabel },
      }),
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- x follows steps
    [loss, lossLabel, steps, t],
  )
  const buildWork = useCallback(
    (fig: Figure) =>
      cartesian(
        nfeForward.length > 0
          ? [
              lines([
                { name: 'forward NFE', ...thin(nfeForward), colour: t.tab3 },
                { name: 'backward NFE', ...thin(nfeBackward), colour: t.tab4, dash: 'dashed' },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'work per iteration',
          x,
          y: { label: 'function evaluations', limits: { kind: 'auto', includeZero: true } },
        },
      ),
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- x follows steps
    [nfeForward, nfeBackward, steps, t],
  )
  const buildExtra = useCallback(
    (fig: Figure) => cartesian(extra.layers, { figure: fig, title: extra.title, x, y: extra.y }),
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- x follows steps
    [extra, steps],
  )
  const marker = (
    <DraggableLine axis="x" value={step} onChange={onPick} min={0} max={steps} step={1} label={`iteration ${step}`} />
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Training"
      purpose="The loss, the work of each iteration and the diagnostics over the run; the iteration marker picks the model shown above."
      caption="Left: the minibatch loss. Middle: function evaluations per iteration, forward and backward (the adjoint's backward solve, or backprop's replay of the recorded steps, which equals the forward count). Right: the diagnostics recorded at each checkpoint. Drag the iteration marker on any chart to show the nearest checkpoint's model in the figure above; it starts at the last checkpoint."
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
        <ResponsiveChart aspect={1.3} build={buildLoss} overlay={marker} />
        <ResponsiveChart aspect={1.3} build={buildWork} overlay={marker} />
        <ResponsiveChart aspect={1.3} build={buildExtra} overlay={marker} />
      </div>
    </FigureFrame>
  )
}

// ── The showcase ────────────────────────────────────────────────────────────────────────────────────────────────

export function NeuralOdeShowcase() {
  const { values, set } = useParams(DEFAULTS)
  const s: Settings = { ...values }
  const trained = useWorkerRun<Settings, Result>(s, (v) => v, createWorker)
  const result = trained.shown?.result ?? null
  const [preset, setPreset] = useState('')
  const [boundary, setBoundary] = useState(true)
  const status = trained.running
    ? `${Math.round(trained.progress * s.steps)} / ${s.steps} iterations`
    : result
      ? `${trained.shown?.settings.steps ?? 0} iterations trained`
      : ''
  const sup = supervised(s)
  const shared = (
    <>
      <ControlPanel title="1 · task and model" columns={4}>
        <Select label="task" value={s.task} options={TASKS} onChange={(v) => set({ task: v })} />
        {s.task === 'classification' && (
          <Select label="data" value={s.classData} options={CLASS_DATA} onChange={(v) => set({ classData: v })} />
        )}
        {s.task === 'density' && (
          <Select label="data" value={s.densityData} options={DENSITY_DATA} onChange={(v) => set({ densityData: v })} />
        )}
        {s.task === 'latent' && (
          <Select label="data" value={s.latentData} options={LATENT_DATA} onChange={(v) => set({ latentData: v })} />
        )}
        {sup && <Select label="model" value={s.model} options={MODELS} onChange={(v) => set({ model: v })} />}
        {sup && s.model === 'anode' && (
          <Choice label="extra dimensions" value={s.augment} options={AUGMENTS} onChange={(v) => set({ augment: v })} />
        )}
        {sup && s.model === 'resnet' && (
          <NumberField
            label="blocks (= Euler steps)"
            value={s.depth}
            onChange={(v) => set({ depth: v })}
            min={1}
            max={100}
            step={1}
            integer
            ladder={[4, 10, 20]}
          />
        )}
        {sup && (
          <Toggle label="time-dependent f(t, x)" value={s.timeDependent} onChange={(v) => set({ timeDependent: v })} />
        )}
        {s.task === 'density' && (
          <Select label="divergence" value={s.estimator} options={ESTIMATORS} onChange={(v) => set({ estimator: v })} />
        )}
        {s.task === 'density' && s.estimator === 'hutchinson' && (
          <Select label="probe ε" value={s.probe} options={PROBES} onChange={(v) => set({ probe: v })} />
        )}
      </ControlPanel>
      <ControlPanel title="2 · solver and gradient" columns={4}>
        {s.task !== 'density' && (
          <Select label="gradient" value={s.gradient} options={GRADIENTS} onChange={(v) => set({ gradient: v })} />
        )}
        <Select label="solver" value={s.method} options={SOLVERS} onChange={(v) => set({ method: v })} />
        {s.method !== 'dormand-prince' ? (
          <NumberField
            label="step size"
            value={s.stepSize}
            onChange={(v) => set({ stepSize: v })}
            min={0.01}
            max={1}
            step={0.01}
            log
            ladder={[0.05, 0.1, 0.25, 0.5]}
          />
        ) : (
          <NumberField
            label="rtol (atol = rtol/100)"
            value={s.rtol}
            onChange={(v) => set({ rtol: v })}
            min={1e-6}
            max={0.1}
            step={1e-6}
            log
            ladder={[1e-2, 1e-3, 1e-4, 1e-5]}
          />
        )}
        {s.task !== 'density' && s.gradient === 'adjoint' && (
          <NumberField
            label="adjoint checkpoints"
            value={s.checkpoints}
            onChange={(v) => set({ checkpoints: v })}
            min={1}
            max={50}
            step={1}
            integer
            ladder={[1, 4, 10]}
          />
        )}
      </ControlPanel>
      <ControlPanel title="3 · training" columns={4}>
        <NumberField
          label="iterations"
          value={s.steps}
          onChange={(v) => set({ steps: v })}
          min={1}
          max={5000}
          step={1}
          integer
          ladder={[100, 200, 300, 500]}
        />
        <NumberField
          label="Adam rate"
          value={s.learningRate}
          onChange={(v) => set({ learningRate: v })}
          min={1e-4}
          max={0.1}
          step={1e-4}
          log
          ladder={[0.003, 0.01, 0.02]}
        />
        {sup && (
          <NumberField
            label="kinetic λ"
            value={s.kinetic}
            onChange={(v) => set({ kinetic: v })}
            min={0}
            max={1}
            step={0.001}
            ladder={[0, 0.001, 0.01, 0.05]}
          />
        )}
        {sup && (
          <NumberField
            label="Jacobian λ"
            value={s.jacobian}
            onChange={(v) => set({ jacobian: v })}
            min={0}
            max={1}
            step={0.001}
            ladder={[0, 0.001, 0.01, 0.05]}
          />
        )}
        {s.task !== 'latent' && (
          <NumberField
            label="field width"
            value={s.hidden}
            onChange={(v) => set({ hidden: v })}
            min={2}
            max={128}
            step={1}
            integer
            ladder={[16, 32, 64]}
          />
        )}
        <NumberField
          label="seed"
          value={s.seed}
          onChange={(v) => set({ seed: v })}
          min={0}
          max={9999}
          step={1}
          integer
        />
      </ControlPanel>
      {s.task === 'classification' && (
        <ControlPanel title="4 · show" columns={2}>
          <Toggle label="decision boundary (P = 0.5)" value={boundary} onChange={setBoundary} />
        </ControlPanel>
      )}
      <TrainBar
        run={trained}
        status={status}
        actions={
          <Select
            label="preset (sets the controls; then press Train)"
            value={preset}
            options={PRESET_OPTIONS}
            onChange={(key) => {
              setPreset(key)
              const p = PRESETS[key]
              if (p) set({ ...DEFAULTS, ...p.values })
            }}
          />
        }
      />
    </>
  )
  if (result === null) return <PendingView shared={shared} />
  if (result.task === 'density') return <CnfView run={result.run} shared={shared} />
  if (result.task === 'latent') return <LatentView run={result.run} shared={shared} />
  return <FlowView run={result.run} shared={shared} boundary={boundary} />
}

/** Before the first run: the controls and an empty chart. */
function PendingView({ shared }: { shared: ReactNode }) {
  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ x: [-2, 2], y: [0, 0], colour: t.grid, width: 0.5 }])], {
        figure: fig,
        title: 'press Train to start',
        aspect: 'equal',
        x: { label: 'z₁', limits: [-2, 2] },
        y: { label: 'z₂', limits: [-2, 2] },
      }),
    [t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title={TITLE}
      purpose={PURPOSE}
      controls={<div className="flex w-full flex-col gap-3">{shared}</div>}
      caption="Choose a task, a model, a solver and a gradient method (or a preset), then press Train: the run trains in the page's worker and its figures appear here, with the training figure below."
    >
      <div className="mx-auto w-full max-w-md">
        <ResponsiveChart aspect={1} build={build} />
      </div>
    </FigureFrame>
  )
}

// ── Classification and regression ─────────────────────────────────────────────────────────────────────────────────

function FlowView({ run, shared, boundary }: { run: OdeRun; shared: ReactNode; boundary: boolean }) {
  const t = useTokens()
  const { shot, index, pick, pickStep } = useCheckpoint(run.checkpoints)
  const T = run.times.length
  const { playback, frame: f } = useTimePlayer(run, T)
  const P = run.shown.length
  const D = run.stateDim
  const oneD = run.dim === 1
  const classify = run.task === 'classification'
  const groups = classify ? run.classes : 2
  // Each shown point's group: its class, or the sign of x(0) for the reflection.
  const group = useMemo(
    () => run.shown.map((i) => (classify ? (run.labels[i] ?? 0) : (run.data[i * run.dim] ?? 0) < 0 ? 0 : 1)),
    [run, classify],
  )
  const groupNames = useMemo(
    () => (classify ? Array.from({ length: run.classes }, (_, k) => `class ${k}`) : ['x(0) < 0', 'x(0) > 0']),
    [run, classify],
  )
  const box = run.box
  // Held for the run: the trajectories' extent over every time and checkpoint (98% of the first coordinates, so a few
  // escaping points do not shrink the rest), between the data's box and twice it (the field's grid).
  const extent = useMemo(() => {
    const all: number[] = []
    for (const c of run.checkpoints)
      for (let i = 0; i < c.paths.length; i += D) {
        const v = c.paths[i] ?? Number.NaN
        if (Number.isFinite(v)) all.push(Math.abs(v))
      }
    all.sort((p, q) => p - q)
    const m = all.length ? (all[Math.floor(0.98 * (all.length - 1))] ?? box) : box
    return Math.ceil(Math.min(Math.max(m * 1.1, box), 2 * box) * 2) / 2
  }, [run, box, D])
  const vectors = useMemo((): FieldArrow[] => {
    if (!shot?.field) return []
    const field = shot.field[shot.field.length === 1 ? 0 : f] ?? []
    if (D === 1) {
      // Direction field (1, f(t, x)) on the (t, x) grid, scaled per axis.
      const tAxis = run.fieldTimes
      const xAxis = run.fieldAxis
      const dt = (tAxis[1] ?? 1) - (tAxis[0] ?? 0)
      const dx = (xAxis[1] ?? 1) - (xAxis[0] ?? 0)
      let m = 0
      for (let i = 1; i < field.length; i += 2) m = Math.max(m, Math.abs(field[i] ?? 0))
      const k = Math.max(1e-9, m / (dx / dt))
      const out: FieldArrow[] = []
      for (let i = 0; i < xAxis.length; i++)
        for (let j = 0; j < tAxis.length; j++) {
          const v = field[2 * (i * tAxis.length + j) + 1] ?? 0
          const len = Math.hypot(1, v / k)
          const ux = (0.8 * dt) / len
          const uy = ux * (v / k) * (dx / dt)
          const t0 = tAxis[j] ?? 0
          const x0 = xAxis[i] ?? 0
          out.push({ from: [t0, x0], to: [t0 + ux, x0 + uy], magnitude: Math.abs(v) })
        }
      return out
    }
    const cell = Math.abs((run.fieldAxis[1] ?? 1) - (run.fieldAxis[0] ?? 0))
    // One scale per checkpoint (over its frames), so an early, weak field still shows its directions.
    return arrows(field, run.fieldAxis, run.fieldAxis, (0.7 * cell) / typicalLength(shot.field))
  }, [run, shot, f, D])

  // Trails and points: for a 1-d state, x(t) against t.
  const drawn = useMemo(() => {
    if (!shot) return null
    if (D === 1) {
      const segs: Polyline[] = Array.from({ length: groups }, () => ({ x: [], y: [] }))
      for (let i = 0; i < P; i++) {
        const line = segs[group[i] ?? 0]
        if (!line) continue
        for (let k = 0; k <= f; k++) {
          line.x.push(run.times[k] ?? 0)
          line.y.push(shot.paths[k * P + i] ?? Number.NaN)
        }
        line.x.push(Number.NaN)
        line.y.push(Number.NaN)
      }
      const now = {
        x: Array.from({ length: P }, () => run.times[f] ?? 0),
        y: Array.from({ length: P }, (_, i) => shot.paths[f * P + i] ?? Number.NaN),
      }
      return { segs, now }
    }
    return { segs: trails(shot.paths, P, D, f, 0, 1, group, groups), now: at(shot.paths, P, D, f, 0, 1) }
  }, [run, shot, f, D, P, group, groups])
  const augmented = useMemo(() => {
    if (!shot || run.kind !== 'anode' || D < 3) return null
    return { segs: trails(shot.paths, P, D, f, 0, D - 1, group, groups), now: at(shot.paths, P, D, f, 0, D - 1) }
  }, [run, shot, f, D, P, group, groups])
  const data = useMemo(() => {
    const n = run.data.length / run.dim
    return run.dim === 2
      ? {
          x: Array.from({ length: n }, (_, i) => run.data[2 * i] ?? 0),
          y: Array.from({ length: n }, (_, i) => run.data[2 * i + 1] ?? 0),
          g: run.labels,
        }
      : { x: run.data, y: run.targets, g: run.data.map((v) => (v < 0 ? 0 : 1)) }
  }, [run])
  const decision = useMemo(
    () => (shot?.decision && classify && run.dim === 2 ? rows(shot.decision, run.decisionAxis.length) : null),
    [run, shot, classify],
  )

  const pathLayers = (d: { segs: Polyline[]; now: Polyline } | null, arrowsToo: boolean): Layer[] =>
    present([
      arrowsToo && vectors.length > 0 && vectorField(vectors, { colour: t.muted, head: 4, width: 1 }),
      d &&
        d.segs.some((s) => s.x.length > 0) &&
        lines(d.segs.flatMap((s, k) => (s.x.length > 0 ? [{ ...s, colour: tab(t, k), width: 1, opacity: 0.5 }] : []))),
      d && points(byGroup(t, d.now, group, groupNames)),
    ])
  const flowTitle =
    D === 1
      ? 'x(t) through the 1-d flow'
      : run.kind === 'sonode'
        ? 'positions x(t) (state is x and velocity)'
        : 'the flow at time t'
  const buildFlow = useCallback(
    (fig: Figure) =>
      cartesian(pathLayers(drawn, true), {
        figure: fig,
        title: flowTitle,
        legend: false,
        ...(oneD && D === 1 ? {} : { aspect: 'equal' as const }),
        x: oneD && D === 1 ? { label: 't', limits: [0, 1] } : { label: 'z₁', limits: [-extent, extent] },
        y: { label: oneD && D === 1 ? 'x(t)' : oneD ? 'z₂ (augmented)' : 'z₂', limits: [-extent, extent] },
      }),
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- pathLayers follows these
    [drawn, vectors, extent, oneD, D, flowTitle, group, groupNames, t],
  )
  const buildAugmented = useCallback(
    (fig: Figure) =>
      cartesian(pathLayers(augmented, false), {
        figure: fig,
        title: 'the augmented coordinate a against z₁',
        legend: false,
        aspect: 'equal',
        x: { label: 'z₁', limits: [-extent, extent] },
        y: { label: 'a (augmented)', limits: [-extent, extent] },
      }),
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- pathLayers follows these
    [augmented, extent, group, groupNames, t],
  )
  const buildDecision = useCallback(
    (fig: Figure) => {
      const marks = points(byGroup(t, data, data.g, groupNames, 3).map((p) => ({ ...p, opacity: 0.7, outline: false })))
      const layers: Layer[] = classify
        ? present([
            decision &&
              heatmap(decision, {
                x: run.decisionAxis,
                y: run.decisionAxis,
                ramp: 'rdbu',
                range: [0, 1],
                centre: 0.5,
                label: 'P(class 1)',
                opacity: 0.7,
              }),
            decision &&
              boundary &&
              contours(decision, {
                x: run.decisionAxis,
                y: run.decisionAxis,
                levels: [0.5],
                colour: t.fg,
                width: 1.5,
                labels: false,
              }),
            marks,
          ])
        : present([
            marks,
            shot?.decision && lines([{ name: 'fit', x: run.decisionAxis, y: shot.decision, colour: t.fg, width: 2.5 }]),
          ])
      return cartesian(layers, {
        figure: fig,
        title: classify ? 'P(class 1) over the inputs' : 'g(x) = −x and the fit',
        legend: false,
        ...(oneD ? {} : { aspect: 'equal' as const }),
        x: { label: 'x₁', limits: [-box, box] },
        y: { label: oneD ? 'g(x)' : 'x₂', limits: [-box, box] },
      })
    },
    [run, shot, decision, boundary, data, groupNames, classify, oneD, box, t],
  )
  const gradients = useMemo(() => {
    const withGrad = run.checkpoints.flatMap((c) => (c.gradient ? [{ step: c.step, g: c.gradient }] : []))
    return {
      x: withGrad.map((c) => c.step),
      rel: withGrad.map((c) => Math.max(1e-12, c.g.relativeError)),
      rec: withGrad.map((c) => Math.max(1e-12, c.g.reconstructionError)),
    }
  }, [run])
  const extra = useMemo(
    () => ({
      title: run.kind === 'resnet' ? 'no ODE: no adjoint' : 'adjoint against backprop',
      y: { label: 'error', scale: 'log' as const },
      layers:
        gradients.x.length > 0
          ? [
              lines([
                { name: 'gradient relative error', x: gradients.x, y: gradients.rel, colour: t.tab5, markers: true },
                {
                  name: 'x(0) reconstruction error',
                  x: gradients.x,
                  y: gradients.rec,
                  colour: t.tab6,
                  dash: 'dashed' as const,
                  markers: true,
                },
              ]),
            ]
          : [],
    }),
    [run, gradients, t],
  )
  const g = shot?.gradient
  return (
    <>
      <FigureFrame
        width="fill"
        height="auto"
        title={TITLE}
        purpose={PURPOSE}
        playback={playback}
        controls={
          <ViewControls
            shared={shared}
            shots={run.checkpoints}
            index={index}
            pick={pick}
            playback={playback}
            times={run.times}
          />
        }
        readouts={[
          { label: 'iteration', value: shot ? String(shot.step) : '—' },
          { label: classify ? 'accuracy' : 'MSE', value: f3(shot?.metric) },
          { label: 'NFE forward / backward', value: `${f3(meanOf(run.nfeForward))} / ${f3(meanOf(run.nfeBackward))}` },
          { label: 'ms per iteration', value: f3(meanOf(run.wallMs)) },
          { label: 'adjoint vs backprop', value: g ? f3(g.relativeError) : '—' },
          {
            label: 'memory, backprop : adjoint',
            value: g ? `${Math.round(g.backpropMemory / g.adjointMemory)} : 1` : '—',
          },
        ]}
        caption={`A neural ODE family composed from omai-engine in the page's worker: the field a two-hidden-layer tanh MLP in omai's ODEBlock (AugmentedODEBlock pads the state with zeros, SecondOrderODEBlock integrates position and velocity), integrated by odeSolver (Euler, RK4 or the adaptive Dormand–Prince RK45) with gradients through the solver's steps or by the adjoint, or a ResNet of untied Euler steps; Adam on minibatches of 128. Left: the learned field (arrows, one scale per checkpoint; per frame when f depends on t), the trails of ${P} points from t = 0 and their positions at t (class colours as in the data; for g(x) = −x the sign of x(0)). A 1-d neural ODE cannot map x to −x: its trajectories x(t) never cross, so the flow is increasing. A disc inside a ring defeats a plain 2-d NODE for the same reason: it can only squeeze the ring between the finite points, with a contorted flow; the augmented NODE's extra coordinate a (middle) lifts the disc over the ring. Right: P(class 1) over the input plane (with the decision boundary on, the ink line is its 0.5 contour), or the fitted g. The RNODE regularisers (kinetic and Jacobian λ) integrate ∫|f|² dt and Hutchinson's ∫|εᵀ∂f/∂z|² dt with the state, always backpropagating through the solver. Below, the training figure: loss, function evaluations per iteration, and at each checkpoint the adjoint gradient's relative error against backprop's and the error of x(0) reconstructed by integrating backwards (more adjoint checkpoints shrink it). Play time t; the model field (or the iteration marker in the training figure) picks the checkpoint.${run.error ? ` Run stopped: ${run.error}` : ''}`}
      >
        <div className={`grid grid-cols-1 gap-2 ${augmented ? 'md:grid-cols-3' : 'md:grid-cols-2'}`}>
          <ResponsiveChart aspect={1} build={buildFlow} />
          {augmented && <ResponsiveChart aspect={1} build={buildAugmented} />}
          <ResponsiveChart aspect={1} build={buildDecision} />
        </div>
      </FigureFrame>
      <TrainingFigure
        steps={run.steps}
        loss={run.loss}
        lossLabel={run.task === 'regression' ? 'squared error' : 'cross-entropy'}
        nfeForward={run.nfeForward}
        nfeBackward={run.nfeBackward}
        step={shot?.step ?? 0}
        onPick={pickStep}
        extra={extra}
      />
    </>
  )
}

// ── Continuous normalising flow ───────────────────────────────────────────────────────────────────────────────────

function CnfView({ run, shared }: { run: CnfRun; shared: ReactNode }) {
  const t = useTokens()
  const { shot, index, pick, pickStep } = useCheckpoint(run.checkpoints)
  const T = run.times.length
  const { playback, frame: f } = useTimePlayer(run, T)
  const box = run.box
  const g = run.gridAxis.length
  const density = useMemo(() => (shot ? rows(shot.density[f] ?? [], g, Math.exp) : null), [shot, f, g])
  const top = useMemo(() => {
    let m = 0
    for (const c of run.checkpoints) for (const d of c.density) for (const v of d) m = Math.max(m, Math.exp(v))
    return m || 0.2
  }, [run])
  const vectors = useMemo(() => {
    if (!shot) return []
    const cell = Math.abs((run.fieldAxis[1] ?? 1) - (run.fieldAxis[0] ?? 0))
    return arrows(shot.field[f] ?? [], run.fieldAxis, run.fieldAxis, (0.7 * cell) / typicalLength(shot.field))
  }, [run, shot, f])
  const samples = useMemo(() => {
    if (!shot) return null
    const S = shot.samples.length / (2 * T)
    return at(shot.samples, S, 2, f, 0, 1)
  }, [shot, f, T])
  const data = useMemo(() => {
    const n = run.data.length / 2
    return {
      x: Array.from({ length: n }, (_, i) => run.data[2 * i] ?? 0),
      y: Array.from({ length: n }, (_, i) => run.data[2 * i + 1] ?? 0),
    }
  }, [run])
  const axes = {
    aspect: 'equal' as const,
    x: { label: 'x₁', limits: [-box, box] as [number, number] },
    y: { label: 'x₂', limits: [-box, box] as [number, number] },
  }
  const buildDensity = useCallback(
    (fig: Figure) =>
      cartesian(
        present([
          density &&
            heatmap(density, { x: run.gridAxis, y: run.gridAxis, ramp: 'blues', range: [0, top], label: 'pₛ(x)' }),
          vectors.length > 0 && vectorField(vectors, { colour: t.fg, head: 4, width: 1 }),
        ]),
        { figure: fig, title: 'density pₛ and the field', legend: false, ...axes },
      ),
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- axes follow box
    [run, density, top, vectors, box, t],
  )
  const buildSamples = useCallback(
    (fig: Figure) =>
      cartesian(
        present([
          points([{ name: 'data', ...data, colour: t.muted, size: 2, opacity: 0.5, outline: false }]),
          samples && points([{ name: 'samples at s', ...samples, colour: t.tab0, size: 3, outline: false }]),
        ]),
        { figure: fig, title: 'samples carried from N(0, I)', legend: false, ...axes },
      ),
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- axes follow box
    [data, samples, box, t],
  )
  const extra = useMemo(() => {
    const c = run.checkpoints
    const x = c.map((k) => k.step)
    const bars = {
      x: c.flatMap((k) => [k.step, k.step, Number.NaN]),
      y: c.flatMap((k) => [k.hutchinson.mean - k.hutchinson.sd, k.hutchinson.mean + k.hutchinson.sd, Number.NaN]),
    }
    return {
      title: 'exact trace against Hutchinson',
      y: { label: 'NLL (nats)' },
      layers:
        c.length > 0
          ? [
              lines([
                { name: 'exact', x, y: c.map((k) => k.hutchinson.exact), colour: t.tab2, markers: true },
                { name: 'Hutchinson ± sd', ...bars, colour: t.tab5, width: 2 },
              ]),
              points([{ name: 'Hutchinson mean', x, y: c.map((k) => k.hutchinson.mean), colour: t.tab5, size: 5 }]),
            ]
          : [],
    }
  }, [run, t])
  return (
    <>
      <FigureFrame
        width="fill"
        height="auto"
        title={TITLE}
        purpose={PURPOSE}
        playback={playback}
        controls={
          <ViewControls
            shared={shared}
            shots={run.checkpoints}
            index={index}
            pick={pick}
            playback={playback}
            times={run.times}
          />
        }
        readouts={[
          { label: 'iteration', value: shot ? String(shot.step) : '—' },
          { label: 'NLL (nats per point)', value: f3(shot?.nll) },
          {
            label: 'Hutchinson NLL ± sd',
            value: shot ? `${f3(shot.hutchinson.mean)} ± ${f3(shot.hutchinson.sd)}` : '—',
          },
          { label: 'NFE forward / backward', value: `${f3(meanOf(run.nfeForward))} / ${f3(meanOf(run.nfeBackward))}` },
          { label: 'ms per iteration', value: f3(meanOf(run.wallMs)) },
        ]}
        caption={`omai's CNF block (FFJORD) with a time-dependent two-hidden-layer tanh field, trained in the worker by maximum likelihood with gradients through the solver's steps (the gradient method and the RNODE regularisers apply to the other tasks only). omai's CNF carries the data from time 0 to the base N(0, I) at time 1: log p(x) = log N(z(1)) + ∫₀¹ tr(∂f/∂z) dt, the trace exact (one vjp per dimension) or Hutchinson's εᵀ(∂f/∂z)ε from one vjp. The figure plays the flow from the base (s = 0) to the data (s = 1), the reverse direction. Left: the density pₛ on a grid (one colour scale per run) with the field in that direction at s. Middle: 600 base samples carried by the flow from the Gaussian to the data (grey). Below, the training figure: the minibatch NLL, function evaluations per iteration, and at each checkpoint the exact NLL of 128 points against Hutchinson's estimate over six probes (mean ± sd). Play s; the model field (or the iteration marker in the training figure) picks the checkpoint.${run.error ? ` Run stopped: ${run.error}` : ''}`}
      >
        <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
          <ResponsiveChart aspect={1} build={buildDensity} />
          <ResponsiveChart aspect={1} build={buildSamples} />
        </div>
      </FigureFrame>
      <TrainingFigure
        steps={run.steps}
        loss={run.loss}
        lossLabel="NLL"
        nfeForward={run.nfeForward}
        nfeBackward={run.nfeBackward}
        step={shot?.step ?? 0}
        onPick={pickStep}
        extra={extra}
      />
    </>
  )
}

// ── Latent ODE ────────────────────────────────────────────────────────────────────────────────────────────────────

function LatentView({ run, shared }: { run: LatentRun; shared: ReactNode }) {
  const t = useTokens()
  const { shot, index, pick, pickStep } = useCheckpoint(run.checkpoints)
  const T = run.times.length
  const { playback, frame: f } = useTimePlayer(run, T)
  const D = run.dim
  const S = run.mask.length / T
  const duration = run.times[T - 1] ?? 4
  const observedEnd = run.times[run.observedUntil - 1] ?? 2
  const traj = useMemo(
    () =>
      Array.from({ length: S }, (_, i) => {
        const val = (a: readonly number[], j: number, k: number) => a[(i * T + j) * D + k] ?? Number.NaN
        const obs = run.times.flatMap((_, j) => ((run.mask[i * T + j] ?? 0) > 0 ? [j] : []))
        return {
          truth: {
            x: D === 1 ? run.times : run.times.map((_, j) => val(run.truth, j, 0)),
            y: run.times.map((_, j) => val(run.truth, j, D === 1 ? 0 : 1)),
          },
          obs: {
            x: obs.map((j) => (D === 1 ? (run.times[j] ?? 0) : val(run.observations, j, 0))),
            y: obs.map((j) => val(run.observations, j, D === 1 ? 0 : 1)),
          },
          pred: shot
            ? {
                x: run.times.slice(0, f + 1).map((tt, j) => (D === 1 ? tt : val(shot.predictions, j, 0))),
                y: run.times.slice(0, f + 1).map((_, j) => val(shot.predictions, j, D === 1 ? 0 : 1)),
              }
            : null,
        }
      }),
    [run, shot, f, S, T, D],
  )
  const latents = useMemo(() => {
    if (!shot) return []
    const L = run.latent
    return Array.from({ length: S }, (_, i) => ({
      x: Array.from({ length: f + 1 }, (_, j) => shot.latents[(j * S + i) * L] ?? Number.NaN),
      y: Array.from({ length: f + 1 }, (_, j) => shot.latents[(j * S + i) * L + 1] ?? Number.NaN),
    }))
  }, [run, shot, f, S])
  const quiver = useMemo(() => {
    if (!shot || run.fieldAxis.length < 2) return []
    const cell = Math.abs((run.fieldAxis[1] ?? 1) - (run.fieldAxis[0] ?? 0))
    return arrows(shot.field, run.fieldAxis, run.fieldAxis, (0.7 * cell) / typicalLength([shot.field]))
  }, [run, shot])
  // Held for the run: the data's range (x), and the latent paths' extent over every checkpoint (z).
  const xRange = useMemo((): [number, number] => {
    const v = [...run.truth, ...run.observations].filter(Number.isFinite)
    const lo = Math.min(...v)
    const hi = Math.max(...v)
    const pad = 0.15 * (hi - lo || 1)
    return [lo - pad, hi + pad]
  }, [run])
  const zExtent = useMemo(() => {
    let m = 2.5
    for (const c of run.checkpoints) for (const v of c.latents) if (Number.isFinite(v)) m = Math.max(m, Math.abs(v))
    return Math.ceil(m * 1.1 * 2) / 2
  }, [run])
  const buildPaths = useCallback(
    (fig: Figure) => {
      const window: Layer[] =
        D === 1
          ? [
              lines([
                {
                  name: 'end of observations',
                  x: [observedEnd, observedEnd],
                  y: xRange,
                  colour: t.muted,
                  dash: 'dashed',
                },
              ]),
            ]
          : []
      return cartesian(
        [
          ...window,
          lines(
            traj.map((tr, k) => ({
              name: `trajectory ${k + 1} (truth)`,
              ...tr.truth,
              colour: tab(t, k),
              dash: 'dashed' as const,
              width: 1,
            })),
          ),
          points(traj.map((tr, k) => ({ name: `trajectory ${k + 1}`, ...tr.obs, colour: tab(t, k), size: 5 }))),
          ...(shot
            ? [
                lines(
                  traj.flatMap((tr, k) =>
                    tr.pred ? [{ name: `decoded ${k + 1}`, ...tr.pred, colour: tab(t, k), width: 2 }] : [],
                  ),
                ),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'observations, truth and the decoded path',
          legend: false,
          ...(D === 1
            ? { x: { label: 't', limits: [0, duration] as [number, number] }, y: { label: 'x(t)', limits: xRange } }
            : {
                aspect: 'equal' as const,
                x: { label: 'x₁', limits: [-1.6, 1.6] as [number, number] },
                y: { label: 'x₂', limits: [-1.6, 1.6] as [number, number] },
              }),
        },
      )
    },
    [traj, shot, D, duration, observedEnd, xRange, t],
  )
  const buildLatent = useCallback(
    (fig: Figure) =>
      cartesian(
        present([
          quiver.length > 0 && vectorField(quiver, { colour: t.muted, head: 4, width: 1 }),
          latents.length > 0 &&
            lines(latents.map((l, k) => ({ name: `trajectory ${k + 1}`, ...l, colour: tab(t, k), width: 2 }))),
          latents.length > 0 &&
            points([
              {
                name: 'z(t)',
                x: latents.map((l) => l.x[l.x.length - 1] ?? Number.NaN),
                y: latents.map((l) => l.y[l.y.length - 1] ?? Number.NaN),
                colour: t.fg,
                size: 7,
              },
            ]),
        ]),
        {
          figure: fig,
          title: 'latent paths z(t) and the latent field',
          legend: false,
          aspect: 'equal',
          x: { label: 'z₁', limits: [-zExtent, zExtent] },
          y: { label: 'z₂', limits: [-zExtent, zExtent] },
        },
      ),
    [quiver, latents, zExtent, t],
  )
  const extra = useMemo(() => {
    const c = run.checkpoints
    return {
      title: 'interpolation and extrapolation',
      y: { label: 'MSE against the truth', scale: 'log' as const },
      layers:
        c.length > 0
          ? [
              lines([
                {
                  name: 'interpolation',
                  x: c.map((k) => k.step),
                  y: c.map((k) => Math.max(1e-12, k.interpolation)),
                  colour: t.tab2,
                  markers: true,
                },
                {
                  name: 'extrapolation',
                  x: c.map((k) => k.step),
                  y: c.map((k) => Math.max(1e-12, k.extrapolation)),
                  colour: t.tab5,
                  dash: 'dashed' as const,
                  markers: true,
                },
              ]),
            ]
          : [],
    }
  }, [run, t])
  return (
    <>
      <FigureFrame
        width="fill"
        height="auto"
        title={TITLE}
        purpose={PURPOSE}
        playback={playback}
        controls={
          <ViewControls
            shared={shared}
            shots={run.checkpoints}
            index={index}
            pick={pick}
            playback={playback}
            times={run.times}
          />
        }
        readouts={[
          { label: 'iteration', value: shot ? String(shot.step) : '—' },
          { label: 'interpolation MSE', value: f3(shot?.interpolation) },
          { label: 'extrapolation MSE', value: f3(shot?.extrapolation) },
          { label: 'NFE forward / backward', value: `${f3(meanOf(run.nfeForward))} / ${f3(meanOf(run.nfeBackward))}` },
          { label: 'ms per iteration', value: f3(meanOf(run.wallMs)) },
        ]}
        caption={`A latent ODE (Rubanova et al., 2019), minimal, composed from omai-engine: a GRUCell reads each trajectory's observed points backwards (irregular: about 40% of the grid times in [0, ${f3(observedEnd)}]) into q(z₀); z₀ is drawn by reparameterisation, omai's ODEBlock with a two-hidden-layer tanh field carries it over [0, ${f3(duration)}] in a 2-d latent space, and a linear decoder maps z(t) to x(t). Trained on the ELBO of the observed points; after t = ${f3(observedEnd)} the model extrapolates. Left: four trajectories' truth (dashed), observations (points) and the decoded path at z₀ = μ up to the time t. Right: their latent paths over the latent field. Below, the training figure: loss, work, and the interpolation and extrapolation errors at checkpoints. Play time t; the model field (or the training figure's marker) picks the checkpoint.${run.error ? ` Run stopped: ${run.error}` : ''}`}
      >
        <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
          <ResponsiveChart aspect={1} build={buildPaths} />
          <ResponsiveChart aspect={1} build={buildLatent} />
        </div>
      </FigureFrame>
      <TrainingFigure
        steps={run.steps}
        loss={run.loss}
        lossLabel="negative ELBO per point"
        nfeForward={run.nfeForward}
        nfeBackward={run.nfeBackward}
        step={shot?.step ?? 0}
        onPick={pickStep}
        extra={extra}
      />
    </>
  )
}
