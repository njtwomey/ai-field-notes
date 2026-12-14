import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { NeuralOdeData, NeuralOdeInput, NeuralOdeKind, NeuralOdeRun, NeuralOdeSolver } from './neural-ode.stage'

const DATASETS: { value: NeuralOdeData; label: string }[] = [
  { value: 'disc', label: 'disc inside a ring (2-D)' },
  { value: 'reflection', label: 'reflection x ↦ −x (1-D)' },
]

const MODELS: { value: NeuralOdeKind; label: string }[] = [
  { value: 'node', label: 'neural ODE' },
  { value: 'anode', label: 'augmented neural ODE (+1 dimension)' },
  { value: 'resnet', label: 'ResNet, 10 blocks of step 1/10' },
]

const SOLVERS: { value: NeuralOdeSolver; label: string }[] = [
  { value: 'rk4', label: 'RK4' },
  { value: 'euler', label: 'Euler' },
]

/** The last finished run, kept while a new one trains. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

const sameInput = (a: NeuralOdeInput, b: NeuralOdeInput) =>
  a.data === b.data &&
  a.kind === b.kind &&
  a.solver === b.solver &&
  a.steps === b.steps &&
  a.learningRate === b.learningRate

export function NeuralOdeExplorer() {
  const tk = useTokens()
  const { values, set } = useParams({
    dataChoice: 'disc' as NeuralOdeData,
    modelKind: 'node' as NeuralOdeKind,
    solver: 'rk4' as NeuralOdeSolver,
    steps: 80,
    learningRate: 0.01,
  })
  const { dataChoice, modelKind, solver, steps, learningRate } = values
  const input: NeuralOdeInput = useMemo(
    () => ({ data: dataChoice, kind: modelKind, solver, steps, learningRate }),
    [dataChoice, modelKind, solver, steps, learningRate],
  )

  // Training takes seconds on omai, so it runs in the stage worker; the last run stays drawn (faded) meanwhile.
  const stages = useMemo(
    () => [
      contentStage<undefined, NeuralOdeRun>({
        name: 'training',
        module: 'neural-ordinary-differential-equations/neural-ode',
        fn: 'trainNeuralOde',
        input: (): NeuralOdeInput => input,
      }),
    ],
    [input],
  )
  const job = useJob<NeuralOdeRun>({ stages, inputs: [dataChoice, modelKind, solver, steps, learningRate] })
  const held = useLastResult(job.phase === 'done' ? job.result : undefined)
  // A run of the other problem is not drawn on this problem's axes.
  const run = held !== undefined && held.input.data === dataChoice ? held : undefined
  const stale = run === undefined || !sameInput(run.input, input)

  const numTimes = run?.times.length ?? 1
  const player = usePlayback(Math.max(1, numTimes), { fps: 60 })
  const { pause, seek } = player
  // A new run opens at t = 0.
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const currentFrame = Math.min(player.frame, Math.max(0, numTimes - 1))
  const currentTime = run?.times[currentFrame] ?? 0

  const isOneD = dataChoice === 'reflection'

  // Points at the current time frame
  const pointCoordinates = useMemo(() => {
    const c0X: number[] = []
    const c0Y: number[] = []
    const c1X: number[] = []
    const c1Y: number[] = []
    if (run) {
      const P = run.labels.length
      const S = run.stateDim
      for (let p = 0; p < P; p++) {
        const offset = (currentFrame * P + p) * S
        // 1-D: the state against time; 2-D: the first two state coordinates.
        const xVal = run.dim === 1 ? currentTime : (run.paths[offset] ?? NaN)
        const yVal = run.dim === 1 ? (run.paths[offset] ?? NaN) : (run.paths[offset + 1] ?? NaN)
        if (run.labels[p] === 0) {
          c0X.push(xVal)
          c0Y.push(yVal)
        } else {
          c1X.push(xVal)
          c1Y.push(yVal)
        }
      }
    }
    return { class0: { x: c0X, y: c0Y }, class1: { x: c1X, y: c1Y } }
  }, [run, currentFrame, currentTime])

  const lossCurve = useMemo(() => {
    const y = run ? run.loss : []
    return { x: y.map((_, i) => i), y }
  }, [run])

  const buildFlow = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            {
              name: 'class 0',
              x: pointCoordinates.class0.x,
              y: pointCoordinates.class0.y,
              colour: tk.tab0,
              size: 5,
              opacity: stale ? 0.35 : 0.9,
            },
            {
              name: 'class 1',
              x: pointCoordinates.class1.x,
              y: pointCoordinates.class1.y,
              colour: tk.tab1,
              size: 5,
              opacity: stale ? 0.35 : 0.9,
            },
          ]),
        ],
        {
          figure: fig,
          title: isOneD ? 'state against time' : 'states in the plane',
          x: { label: isOneD ? 'time t' : 'state z₁', limits: isOneD ? [0, 1] : [-2.5, 2.5] },
          y: { label: isOneD ? 'state z(t)' : 'state z₂', limits: isOneD ? [-2, 2] : [-2.5, 2.5] },
        },
      ),
    [pointCoordinates, isOneD, stale, tk],
  )
  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'loss', x: lossCurve.x, y: lossCurve.y, colour: tk.tab0 }])], {
        figure: fig,
        title: 'training loss',
        legend: false,
        x: { label: 'Adam step', limits: [0, steps] },
        y: { label: isOneD ? 'squared error' : 'cross-entropy', limits: [0, isOneD ? 1.6 : 1.3] },
      }),
    [lossCurve, steps, isOneD, tk],
  )

  const finalLoss = run?.loss[run.loss.length - 1]
  return (
    <FigureFrame
      title="What a flow cannot do"
      width="fill"
      height="auto"
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <Select
              width="auto"
              label="problem"
              value={dataChoice}
              options={DATASETS}
              onChange={(v) => set({ dataChoice: v })}
            />
            <Select
              width="auto"
              label="model"
              value={modelKind}
              options={MODELS}
              onChange={(v) => set({ modelKind: v })}
            />
            <Select label="solver" value={solver} options={SOLVERS} onChange={(v) => set({ solver: v })} />
            <NumberField
              label="Adam steps"
              value={steps}
              onChange={(v) => set({ steps: v })}
              min={10}
              max={300}
              integer
              ladder={[40, 80, 140, 200]}
            />
            <NumberField
              label="learning rate"
              value={learningRate}
              onChange={(v) => set({ learningRate: v })}
              min={0.001}
              max={0.1}
              ladder={[0.003, 0.01, 0.03]}
            />
          </div>
          <div className="flex flex-col gap-1">
            <span className="text-xs text-muted-foreground">flow of the trained field from t = 0 to 1</span>
            <Player
              controller={player}
              stamp={(f) =>
                job.phase === 'running'
                  ? `training… ${Math.round(100 * job.progress)}%`
                  : `t = ${formatNumber(run?.times[f] ?? 0)}`
              }
            />
          </div>
        </div>
      }
      readouts={[
        {
          label: 'final loss',
          value:
            job.phase === 'error'
              ? `failed: ${String(job.error)}`
              : finalLoss !== undefined && !stale
                ? formatNumber(Number(finalLoss.toFixed(4)))
                : 'training…',
        },
        { label: 'time t', value: formatNumber(Number(currentTime.toFixed(2))) },
        {
          label: 'field evaluations per forward pass',
          value: run && !stale ? (run.evaluations > 0 ? run.evaluations : '10 blocks') : '—',
        },
        { label: 'state dimension', value: run ? run.stateDim : 2 },
      ]}
      caption="Each model is trained with Adam on 240 points of a disc ($r \le 0.5$, class 0) inside a ring ($1 \le r \le 1.5$, class 1) followed by a linear read-out, or on 40 points of the reflection $x \mapsto -x$ on $[-1, 1]$. The player moves the points along the trained flow. At the defaults (80 steps, rate 0.01, RK4 with step 0.1) the final losses on the disc are 0.29 for the neural ODE, 0.06 for the augmented one and 0.008 for the ResNet. On the reflection the neural ODE stays at 0.35, the loss of predicting 0 everywhere, because one-dimensional trajectories cannot cross; the augmented model reaches 0.0004 by passing points around each other in the extra dimension. The ResNet's steps of 1/10 keep it close to a flow, so it also stays at 0.35."
      playback={player}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.2} build={buildFlow} />
        <ResponsiveChart aspect={1.2} build={buildLoss} />
      </div>
    </FigureFrame>
  )
}
