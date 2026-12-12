/**
 * The lab's gym trainer, on omai: nothing trains until Train is pressed; the run (./gym-run.ts, omai
 * `trainingAlgorithm` on an omai environment and agent) trains in ./gym.worker.ts through `useJob` and a
 * `workerStage`, and a changed setting marks the shown run as stale until Train is pressed again. Drag the line on the
 * learning curve to pick an episode: `replay` plays the training episode as it happened, `evaluate` plays a fresh
 * greedy episode of the policy as it stood then (the nearest snapshot at or before it). The cart-pole is drawn by its
 * omai render in a `SceneView`; the pendulum is a rod in an equal-aspect chart, with a draggable evaluation start.
 * Pages own their settings and the training-run row (`useTrainingRun`), so a preset can set the budget too.
 */
import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react'
import { cartPole, type CartPoleState } from 'omai-engine/environments'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { workerStage } from 'omai-render/producer'
import {
  Choice,
  ControlPanel,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  NumberField,
  onCircle,
  Player,
  ResponsiveChart,
  SceneView,
  useJob,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'
import { formatValue } from '@lab/views/format'
import { evaluateGym, type GymRunInput, type GymRunResult, type GymSetup, type PlayedEpisode } from './gym-run'

export type Budget = 'episodes' | 'steps'
export type TrainerMode = 'replay' | 'evaluate'

/** A page's default training run: its budget in episodes or environment steps, and the seed (default 1). */
export interface TrainingRunDefaults {
  readonly budget: Budget
  readonly episodes: number
  readonly steps: number
  readonly seed?: number
}

/** The training-run row's values, held by the page (so a preset can set the budget). */
export function useTrainingRun(defaults: TrainingRunDefaults) {
  return useParams({
    budget: defaults.budget as Budget,
    episodes: defaults.episodes,
    steps: defaults.steps,
    seed: defaults.seed ?? 1,
  })
}
export type TrainingRun = ReturnType<typeof useTrainingRun>

/** An agent scalar (a name of the agent's `stats`) drawn against episode. */
export interface ScalarSpec {
  readonly key: string
  readonly label: string
}

export interface GymTrainerProps {
  readonly title: string
  readonly purpose: ReactNode
  readonly caption: ReactNode
  readonly setup: GymSetup
  readonly run: TrainingRun
  /** The training-run row's title, e.g. "3 · training run". */
  readonly runTitle: string
  /** The page's own control panels, above the training run. */
  readonly controls?: ReactNode
  /** Extra buttons or notes beside Train (a preset). */
  readonly actions?: ReactNode
  /** At most three agent scalars, drawn against episode. */
  readonly scalars?: readonly ScalarSpec[]
  /** The episode player's steps per second (default 60). */
  readonly fps?: number
  /** The mode an episode opens in (default replay). */
  readonly initialMode?: TrainerMode
  /** The pendulum's evaluation start theta0 (radians, 0 upright), dragged on the rod's circle. */
  readonly start?: { readonly theta: number; readonly onChange: (theta: number) => void }
}

const createWorker = () => new Worker(new URL('./gym.worker.ts', import.meta.url), { type: 'module' })

const MODES: { value: TrainerMode; label: string }[] = [
  { value: 'replay', label: 'replay the training episode' },
  { value: 'evaluate', label: 'evaluate the greedy policy then' },
]
const BUDGETS: { value: Budget; label: string }[] = [
  { value: 'episodes', label: 'episodes' },
  { value: 'steps', label: 'environment steps' },
]
const STILL = new Set(['random', 'lqr', 'swingUp'])
const AVERAGE = 20
const TRAIL = 12
const CARTPOLE = cartPole.create()
const RING = Array.from({ length: 97 }, (_, i) => (2 * Math.PI * i) / 96)

const button = (on: boolean) =>
  `rounded border px-2 py-0.5 text-xs ${on ? 'border-current font-semibold' : 'border-current/20'}`
const fmt = (v: number | undefined) =>
  v === undefined || !Number.isFinite(v) ? '—' : formatValue(Number(v.toPrecision(4)))
const wrapAngle = (a: number) => a - 2 * Math.PI * Math.floor((a + Math.PI) / (2 * Math.PI))
const same = (a: GymRunInput, b: GymRunInput) => JSON.stringify(a) === JSON.stringify(b)

/** The trailing mean of the last `w` values at each index. */
function trailingMean(y: readonly number[], w: number): number[] {
  return y.map((_, i) => {
    const lo = Math.max(0, i - w + 1)
    let s = 0
    for (let k = lo; k <= i; k++) s += y[k] ?? 0
    return s / (i - lo + 1)
  })
}

/** The per-step series of an environment: three panels under the scene. */
function stepSeries(env: GymSetup['env']['kind'], ep: PlayedEpisode) {
  const steps = ep.states.map((_, i) => i)
  const acted = ep.actions.map((_, i) => i)
  if (env === 'cartPole')
    return [
      { title: 'cart position', label: 'x (m)', x: steps, y: ep.states.map((s) => s[0] ?? 0), dots: false },
      {
        title: 'pole angle',
        label: 'θ (°)',
        x: steps,
        y: ep.states.map((s) => ((s[2] ?? 0) * 180) / Math.PI),
        dots: false,
      },
      { title: 'push', label: 'action (0 left, 1 right)', x: acted, y: [...ep.actions], dots: true },
    ]
  return [
    {
      title: 'angle',
      label: 'θ (rad, 0 upright)',
      x: steps,
      y: ep.states.map((s) => wrapAngle(s[0] ?? 0)),
      dots: false,
    },
    { title: 'angular velocity', label: 'θ̇ (rad/s)', x: steps, y: ep.states.map((s) => s[1] ?? 0), dots: false },
    { title: 'torque', label: 'u (N·m)', x: acted, y: [...ep.actions], dots: false },
  ]
}

/** Train any setup in the worker, pick an episode on its learning curve and play it (module docs). */
export function GymTrainer(p: GymTrainerProps) {
  const t = useTokens()
  const { values: rv, set: setRun } = p.run
  const { setup } = p
  const input: GymRunInput = useMemo(
    () => ({
      setup,
      budget: rv.budget === 'episodes' ? { episodes: rv.episodes, seed: rv.seed } : { steps: rv.steps, seed: rv.seed },
    }),
    [setup, rv.budget, rv.episodes, rv.steps, rv.seed],
  )
  // A run starts on Train: the job is idle until a request exists, and each request is a new input.
  const [requested, setRequested] = useState<GymRunInput | null>(null)
  const stages = useMemo(
    () => [workerStage<unknown, GymRunResult>({ name: 'training', createWorker, input: () => requested })],
    [requested],
  )
  const job = useJob<GymRunResult>({ stages, inputs: [requested], active: requested !== null })
  const [trained, setTrained] = useState<{ input: GymRunInput; result: GymRunResult } | null>(null)
  const [pick, setPick] = useState(0)
  if (job.phase === 'done' && job.result !== undefined && requested !== null && trained?.result !== job.result) {
    setTrained({ input: requested, result: job.result })
    setPick(job.result.returns.length - 1)
  }
  const running = requested !== null && job.phase !== 'done' && job.phase !== 'error'
  const stale = trained !== null && !same(trained.input, input)
  const result = trained?.result ?? null
  const count = result?.returns.length ?? 0
  const at = Math.max(0, Math.min(count - 1, pick))
  const [mode, setMode] = useState<TrainerMode>(p.initialMode ?? 'replay')

  // Evaluation: the trained run's snapshot at or before the picked episode, or (before any run) an agent that does not
  // learn, as it is.
  const snapshot = result
    ? ([...result.snapshots].reverse().find((s) => s.episode <= at) ?? result.snapshots[0])
    : undefined
  const theta0 = p.start?.theta
  const evaluation = useMemo(() => {
    if (mode !== 'evaluate') return null
    const start = theta0 === undefined ? undefined : [theta0, 0]
    if (trained !== null && snapshot !== undefined)
      return evaluateGym(trained.input.setup, snapshot.state, start, trained.input.budget.seed)
    return STILL.has(setup.agent.kind) ? evaluateGym(setup, null, start, rv.seed) : null
  }, [mode, theta0, trained, snapshot, setup, rv.seed])
  const replay: PlayedEpisode | null = useMemo(() => {
    const ep = result?.episodes[at]
    return result && ep ? { ...ep, return: result.returns[at] ?? 0 } : null
  }, [result, at])
  const episode = mode === 'evaluate' ? evaluation : replay
  const length = episode?.states.length ?? 1
  const pb = usePlayback(Math.max(1, length), { fps: p.fps ?? 60 })
  const { seek } = pb
  useEffect(() => seek(0), [episode, seek])
  const frame = Math.max(0, Math.min(length - 1, pb.frame))
  const state = episode?.states[frame]
  const envKind = setup.env.kind

  // ── The learning curve ──
  const returns = result?.returns ?? []
  const averaged = useMemo(() => trailingMean(returns, AVERAGE), [returns])
  const episodeAxis = useMemo(() => returns.map((_, i) => i + 1), [returns])
  const buildCurve = useCallback(
    (fig: Figure) =>
      cartesian(
        count > 0
          ? [
              points([{ name: 'return', x: episodeAxis, y: [...returns], colour: slot(t, 0), size: 4, opacity: 0.45 }]),
              lines([{ name: `mean of ${AVERAGE}`, x: episodeAxis, y: averaged, colour: slot(t, 0), width: 2 }]),
              ...(snapshot && mode === 'evaluate'
                ? [
                    points([
                      {
                        name: 'policy snapshot',
                        x: [snapshot.episode + 1],
                        y: [returns[snapshot.episode] ?? 0],
                        colour: t.fg,
                        size: 9,
                        symbol: 'emptyCircle',
                      },
                    ]),
                  ]
                : []),
            ]
          : [],
        {
          figure: fig,
          title: count > 0 ? `learning curve${stale ? ' (settings changed since)' : ''}` : 'press Train to start',
          legend: false,
          x: { label: 'episode', limits: [1, Math.max(2, count)] },
          y: { label: 'return' },
        },
      ),
    [count, episodeAxis, returns, averaged, snapshot, mode, stale, t],
  )

  // ── The scene ──
  const cartScene = useMemo(
    () =>
      CARTPOLE.render(
        (state ? [state[0] ?? 0, state[1] ?? 0, state[2] ?? 0, state[3] ?? 0] : [0, 0, 0, 0]) as CartPoleState,
      ),
    [state],
  )
  const trail = episode ? episode.states.slice(Math.max(0, frame - TRAIL), frame + 1).map((s) => s[0] ?? 0) : []
  const theta = state?.[0] ?? theta0 ?? Math.PI
  const buildPendulum = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'circle', x: RING.map(Math.sin), y: RING.map(Math.cos), colour: t.muted, width: 1, dash: 'dotted' },
            {
              name: 'trail',
              x: trail.map(Math.sin),
              y: trail.map(Math.cos),
              colour: slot(t, 0),
              width: 3,
              opacity: 0.3,
            },
            { name: 'rod', x: [0, Math.sin(theta)], y: [0, Math.cos(theta)], colour: slot(t, 0), width: 6 },
          ]),
          points([
            { name: 'bob', x: [Math.sin(theta)], y: [Math.cos(theta)], colour: slot(t, 0), size: 16 },
            { name: 'pivot', x: [0], y: [0], colour: t.fg, size: 7 },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          title: episode ? `step ${frame} of ${length - 1}` : 'pendulum',
          x: { limits: [-1.95, 1.95], show: false, splitLine: false },
          y: { limits: [-1.3, 1.3], show: false, splitLine: false },
        },
      ),
    [trail, theta, episode, frame, length, t],
  )

  // ── Per-step series and scalars ──
  const series = episode ? stepSeries(envKind, episode) : []
  const buildSeries = (i: number) => (fig: Figure) => {
    const s = series[i]
    return cartesian(
      s
        ? [
            s.dots
              ? points([{ name: s.title, x: s.x, y: s.y, colour: slot(t, i), size: 4 }])
              : lines([{ name: s.title, x: s.x, y: s.y, colour: slot(t, i), width: 1.5 }]),
          ]
        : [],
      {
        figure: fig,
        legend: false,
        title: s?.title ?? '',
        x: { label: 'step', limits: [0, Math.max(1, length - 1)] },
        y: { label: s?.label ?? '' },
      },
    )
  }
  const scalarSpecs = (p.scalars ?? []).slice(0, 3)
  const buildScalar = (spec: ScalarSpec, i: number) => (fig: Figure) =>
    cartesian(
      result
        ? [
            lines([
              {
                name: spec.label,
                x: episodeAxis,
                y: [...(result.scalars[spec.key] ?? [])],
                colour: slot(t, 3 + i),
                width: 1.5,
              },
            ]),
          ]
        : [],
      {
        figure: fig,
        legend: false,
        title: spec.label,
        x: { label: 'episode', limits: [1, Math.max(2, count)] },
        y: { label: spec.label },
      },
    )

  const lastMean = count > 0 ? averaged[count - 1] : undefined
  const budgetText = (r: GymRunInput) =>
    r.budget.episodes !== undefined
      ? `${r.budget.episodes} episodes`
      : `${(r.budget.steps ?? 0).toLocaleString()} steps`
  const status = running
    ? `${Math.round(100 * job.progress)} % of ${requested ? budgetText(requested) : ''}`
    : job.phase === 'error'
      ? `failed: ${String(job.error)}`
      : result
        ? `${count} episodes, ${result.steps.toLocaleString()} steps in ${(result.ms / 1000).toFixed(1)} s${stale ? ' · settings changed: Train again to use them' : ''}`
        : 'not trained'
  const lineOverlay = (
    <DraggableLine
      axis="x"
      value={frame}
      onChange={(v) => seek(Math.max(0, Math.min(length - 1, Math.round(v))))}
      min={0}
      max={Math.max(1, length - 1)}
      step={1}
      label="step"
    />
  )
  const playedLabel =
    mode === 'evaluate'
      ? snapshot
        ? `greedy return (policy after episode ${snapshot.episode + 1})`
        : 'return (agent as it is)'
      : `episode ${at + 1} return`
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title={p.title}
      purpose={p.purpose}
      playback={pb}
      controls={
        <div className="flex flex-col gap-2">
          {p.controls}
          <ControlPanel title={p.runTitle} columns={3}>
            <Choice label="budget in" value={rv.budget} options={BUDGETS} onChange={(v) => setRun({ budget: v })} />
            {rv.budget === 'episodes' ? (
              <NumberField
                label="episodes"
                value={rv.episodes}
                onChange={(v) => setRun({ episodes: v })}
                min={1}
                max={5000}
                integer
                ladder={[8, 50, 200, 500]}
              />
            ) : (
              <NumberField
                label="steps"
                value={rv.steps}
                onChange={(v) => setRun({ steps: v })}
                min={100}
                max={500_000}
                integer
                log
                ladder={[2000, 12_000, 20_000, 50_000]}
              />
            )}
            <NumberField
              label="seed"
              value={rv.seed}
              onChange={(v) => setRun({ seed: v })}
              min={0}
              max={9999}
              integer
              ladder={false}
            />
          </ControlPanel>
          <div className="flex flex-wrap items-center gap-3 text-xs">
            <button type="button" className={button(true)} onClick={() => setRequested(running ? null : { ...input })}>
              {running ? 'Stop' : trained ? 'Retrain' : 'Train'}
            </button>
            <div className="h-1.5 w-48 rounded bg-current/10">
              <div
                className="h-1.5 rounded"
                style={{
                  width: `${Math.round(100 * (running ? job.progress : result ? 1 : 0))}%`,
                  background: slot(t, 0),
                }}
              />
            </div>
            <span className="opacity-70" style={stale ? { color: t.danger } : undefined}>
              {status}
            </span>
            {p.actions}
          </div>
          <ControlPanel title="episode" columns={1}>
            <Choice label="play" value={mode} options={MODES} onChange={setMode} />
          </ControlPanel>
          <Player controller={pb} stamp={(f) => `step ${Math.min(f, length - 1)} of ${length - 1}`} />
        </div>
      }
      readouts={[
        { label: 'episodes', value: result ? count : '—' },
        { label: 'environment steps', value: result ? result.steps.toLocaleString() : '—' },
        { label: `mean return, last ${AVERAGE}`, value: fmt(lastMean) },
        { label: playedLabel, value: fmt(episode?.return) },
        { label: 'ended', value: episode ? (episode.terminated ? 'terminated' : 'time limit') : '—' },
      ]}
      caption={p.caption}
    >
      <div className="flex flex-col gap-2" style={{ opacity: running ? 0.6 : 1 }}>
        <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
          <ResponsiveChart
            aspect={1.5}
            build={buildCurve}
            overlay={
              count > 0 ? (
                <DraggableLine
                  axis="x"
                  value={at + 1}
                  onChange={(v) => setPick(Math.max(0, Math.min(count - 1, Math.round(v) - 1)))}
                  min={1}
                  max={Math.max(1, count)}
                  step={1}
                  label="episode"
                />
              ) : undefined
            }
          />
          {envKind === 'cartPole' ? (
            <div role="img" aria-label="the cart-pole at the current step">
              <SceneView scene={cartScene} style={{ width: '100%' }} />
            </div>
          ) : (
            <ResponsiveChart
              aspect={1.5}
              build={buildPendulum}
              overlay={
                p.start ? (
                  <DraggablePoints
                    points={[[Math.sin(p.start.theta), Math.cos(p.start.theta)]]}
                    constrain={onCircle([0, 0], 1)}
                    labels={['start θ₀']}
                    onChange={(pts) => {
                      const q = pts[0]
                      if (q && p.start) p.start.onChange(Math.atan2(q[0], q[1]))
                    }}
                  />
                ) : undefined
              }
            />
          )}
        </div>
        {episode && (
          <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
            {series.map((s, i) => (
              <ResponsiveChart key={s.title} aspect={1.6} build={buildSeries(i)} overlay={lineOverlay} />
            ))}
          </div>
        )}
        {scalarSpecs.length > 0 && result && (
          <div className="grid grid-cols-1 gap-2 md:grid-cols-3">
            {scalarSpecs.map((s, i) => (
              <ResponsiveChart key={s.key} aspect={1.6} build={buildScalar(s, i)} />
            ))}
          </div>
        )}
      </div>
    </FigureFrame>
  )
}
