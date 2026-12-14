import { useCallback, useMemo, useState } from 'react'
import { cartesian, type Curve, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { ComponentSelection, SvfmInput, SvfmResult, SvfmTask as Task } from './svfm.stage'

type Regulariser = 'none' | 'transport' | 'variance'

/** The last finished run, kept while a new one trains. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

const TASKS: { value: Task; label: string }[] = [
  { value: 'splitting', label: '1D Trajectory Splitting (one-to-many)' },
  { value: 'crossing', label: '1D Trajectory Crossing (intersection)' },
  { value: 'scaling', label: 'Scale variance divergence' },
]

const MODELS: { value: 'svfm' | 'node'; label: string }[] = [
  { value: 'svfm', label: 'SVFM (Stochastic Vector Field Mixture)' },
  { value: 'node', label: 'Deterministic Neural ODE (single VF)' },
]

const SELECTIONS: { value: ComponentSelection; label: string }[] = [
  { value: 'pick-and-stick', label: 'Pick-and-stick (sample component at $t_0$)' },
  { value: 'forward-filtering', label: 'Forward filter (continuous dynamic switching)' },
]

const REGULARISERS: { value: Regulariser; label: string }[] = [
  { value: 'none', label: 'Standard NLL only' },
  { value: 'transport', label: 'Transport regulariser $L_T$' },
  { value: 'variance', label: 'Variance regulariser $L_V$' },
]

export function SvfmExplorer() {
  const tk = useTokens()
  const [task, setTask] = useState<Task>('splitting')
  const [model, setModel] = useState<'svfm' | 'node'>('svfm')
  const [components, setComponents] = useState(2)
  const [selection, setSelection] = useState<ComponentSelection>('pick-and-stick')
  const [regulariser, setRegulariser] = useState<Regulariser>('none')
  const [steps, setSteps] = useState(120)

  const isMixture = model === 'svfm'

  // Training takes about a second on omai, so it runs in the stage worker; the last run stays drawn (faded) meanwhile.
  const input: SvfmInput = useMemo(
    () => ({
      task,
      model,
      components,
      selection,
      transport: regulariser === 'transport',
      variance: regulariser === 'variance',
      steps,
    }),
    [task, model, components, selection, regulariser, steps],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, SvfmResult>({
        name: 'training',
        module: 'stochastic-vector-field-mixtures/svfm',
        fn: 'trainSvfm',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<SvfmResult>({ stages, inputs: [input] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined) ?? null
  const stale = run === null || JSON.stringify(run.input) !== JSON.stringify(input)

  const numFrames = run?.frameTimes.length ?? 1
  const player = usePlayback(Math.max(1, numFrames), { fps: 10 })
  const currentFrame = Math.min(player.frame, Math.max(0, numFrames - 1))
  const currentTime = run?.frameTimes[currentFrame] ?? 0

  // Trajectory paths over time
  const trajectories = useMemo(() => {
    if (!run) return []
    const P = run.targets.length
    const F = run.frameTimes.length
    const S = 1
    const paths = run.paths

    const list: { key: number; x: number[]; y: number[] }[] = []
    for (let p = 0; p < P; p++) {
      const xs: number[] = []
      const ys: number[] = []
      for (let f = 0; f < F; f++) {
        xs.push(run.frameTimes[f])
        ys.push(paths[(f * P + p) * S])
      }
      list.push({ key: p, x: xs, y: ys })
    }
    return list
  }, [run])

  // Points at the current frame
  const currentPoints = useMemo(() => {
    if (!run) return { x: [], y: [] }
    const P = run.targets.length
    const xs: number[] = []
    const ys: number[] = []
    for (let p = 0; p < P; p++) {
      xs.push(currentTime)
      ys.push(run.paths[currentFrame * P + p] ?? NaN)
    }
    return { x: xs, y: ys }
  }, [run, currentFrame, currentTime])

  // Target points at final time
  const targetPoints = useMemo(() => {
    if (!run) return { x: [], y: [] }
    return { x: run.targets.map(() => 1), y: run.targets }
  }, [run])

  // π_k(t) at the grid times, averaged over the points' mean paths
  const piCurves = useMemo(() => {
    if (!run || run.components < 2) return []
    const K = run.components
    const F = run.gridTimes.length
    const P = run.targets.length
    const pi = run.weights

    const curves: { name: string; x: number[]; y: number[]; colorSlot: number }[] = []
    for (let k = 0; k < K; k++) {
      const xs: number[] = []
      const ys: number[] = []
      for (let f = 0; f < F; f++) {
        let sum = 0
        for (let p = 0; p < P; p++) {
          sum += pi[(f * P + p) * K + k] ?? NaN
        }
        xs.push(run.gridTimes[f] ?? NaN)
        ys.push(sum / P)
      }
      curves.push({
        name: `Component ${k + 1}`,
        x: xs,
        y: ys,
        colorSlot: k,
      })
    }
    return curves
  }, [run])

  const lossCurve = useMemo(() => {
    if (!run) return { x: [0, 1], y: [0, 0] }
    const arr = Array.from(run.loss)
    const xs = arr.map((_, i) => (i + 1) / (arr.length || 1))
    return { x: xs, y: arr }
  }, [run])

  const buildFlow = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            trajectories.map((traj): Curve => ({
              name: 'trajectories',
              x: traj.x,
              y: traj.y,
              colour: tk.tab0,
              width: 1,
              opacity: stale ? 0.35 : 1,
            })),
          ),
          points([
            {
              name: 'state at $t$',
              x: currentPoints.x,
              y: currentPoints.y,
              colour: tk.tab1,
              size: 5,
              opacity: stale ? 0.35 : 0.9,
            },
            { name: 'targets', x: targetPoints.x, y: targetPoints.y, colour: tk.tab2, size: 4 },
          ]),
        ],
        {
          figure: fig,
          title: 'Continuous flow trajectories $h(t)$',
          x: { label: 'Time $t$', limits: [0, 1] },
          y: { label: 'State $x(t)$', limits: [-2.5, 2.5] },
        },
      ),
    [trajectories, currentPoints, targetPoints, stale, tk],
  )
  const buildWeights = useCallback(
    (fig: Figure) => {
      const slots = [tk.tab0, tk.tab1, tk.tab2, tk.tab3]
      const mixture = run !== null && run.components > 1
      return cartesian(
        [
          lines(
            mixture
              ? piCurves.map((c): Curve => ({ name: c.name, x: c.x, y: c.y, colour: slots[c.colorSlot] }))
              : [{ name: 'loss', x: lossCurve.x, y: lossCurve.y, colour: tk.tab0 }],
          ),
        ],
        {
          figure: fig,
          title: mixture ? 'Component posterior weights $\\pi_k(t)$' : 'Model loss',
          x: { label: 'Time $t$', limits: [0, 1] },
          y: { label: mixture ? 'Posterior weight $\\pi_k(t)$' : 'Training loss', limits: [0, 1.2] },
        },
      )
    },
    [run, piCurves, lossCurve, tk],
  )

  return (
    <FigureFrame
      title="Stochastic Vector Field Mixtures (SVFM) Trajectory Modelling"
      purpose="Visualise multi-modal trajectory bifurcations, path crossings, and mixture component switching vs standard neural ODEs."
      width="fill"
      height="auto"
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <Select width="auto" label="ODE failure scenario" value={task} options={TASKS} onChange={setTask} />
            <Select width="auto" label="Architecture" value={model} options={MODELS} onChange={setModel} />
          </div>
          <div className="flex flex-wrap items-end gap-3">
            <NumberField
              label="Components $K$"
              value={components}
              onChange={setComponents}
              min={2}
              max={4}
              integer
              disabled={!isMixture}
            />
            <Select
              width="fill"
              label="Component selection"
              value={selection}
              options={SELECTIONS}
              disabled={!isMixture}
              onChange={setSelection}
            />
            <Select
              width="auto"
              label="Path loss"
              value={regulariser}
              options={REGULARISERS}
              onChange={setRegulariser}
            />
            <NumberField
              label="Training steps"
              value={steps}
              onChange={setSteps}
              min={10}
              max={400}
              integer
              ladder={[60, 120, 200, 300]}
            />
          </div>
          <div className="flex flex-col gap-1">
            <span className="text-xs text-muted-foreground">Flow animation</span>
            <Player
              controller={player}
              stamp={(f) =>
                job.phase === 'running'
                  ? `training… ${Math.round(100 * job.progress)}%`
                  : `$t$ = ${formatNumber(run?.frameTimes[f] ?? 0)}`
              }
            />
          </div>
        </div>
      }
      readouts={[
        {
          label: 'Loss',
          value:
            job.phase === 'error'
              ? `failed: ${String(job.error)}`
              : run && !stale && run.loss.length > 0
                ? formatNumber(Number((run.loss[run.loss.length - 1] ?? NaN).toFixed(4)))
                : 'training…',
        },
        { label: 'Components', value: isMixture ? components : 1 },
        { label: 'Time $t$', value: formatNumber(Number(currentTime.toFixed(2))) },
        { label: 'Solver steps', value: run ? run.gridTimes.length - 1 : '—' },
      ]}
      caption={
        'Stochastic Vector Field Mixtures (SVFM; Twomey et al., 2020). Left: trajectories $x(t)$ sampled from the trained model (blue), the states at the current time $t$ (orange) and the training targets (green). Each point draws its component from $\\pi(t_0)$; under forward filtering it redraws the component at each of the five grid times. The flow animation moves the states forward in time. With more components, more training steps are needed before every component fits part of the targets. Right: for SVFM, the average posterior weight $\\pi_k(t)$ of each component over time; for the neural ODE, the training loss. A neural ODE is deterministic, so by Picard–Lindelöf uniqueness its 1D trajectories can neither split (one start, several futures) nor cross. SVFM mixes $K$ vector fields with learned switching probabilities $\\pi_k(t)$, so trajectories can be routed stochastically between fields, and the transport and variance path losses keep them smooth.'
      }
      playback={player}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.2} build={buildFlow} />
        <ResponsiveChart aspect={1.2} build={buildWeights} />
      </div>
    </FigureFrame>
  )
}
