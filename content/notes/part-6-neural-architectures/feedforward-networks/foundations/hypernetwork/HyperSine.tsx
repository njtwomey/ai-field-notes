import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { mlp, Tanh } from 'omai-engine/nn'
import { keyFromPath } from 'omai-engine/random'
import { tensor, toFlat, type Value } from 'omai-engine/tensor'
import { contentStage } from '@/workers/stage'
import { generated, hyperNetwork, paramsFrom, targetLayout } from '../_shared/hypernetwork'
import type { HyperInput, HyperRun } from './hyper.stage'
import { AMPLITUDE, CONCAT, condition, HIDDEN, PHASE, TARGET, X_RANGE } from './sine-tasks'

/** The value once it has stopped changing for ms milliseconds, so training follows a field when it settles. */
function useSettled<T>(value: T, ms = 250): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/** The last finished result, kept on screen while the next run trains. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

const LAYOUT = targetLayout(TARGET)
const XS = Array.from({ length: 201 }, (_, i) => X_RANGE[0] + ((X_RANGE[1] - X_RANGE[0]) * i) / 200)
const INDEX = Array.from({ length: LAYOUT.count }, (_, i) => i)
const clamp = (v: number, [lo, hi]: [number, number]) => Math.min(hi, Math.max(lo, v))

/**
 * A hypernetwork trained on sine tasks y = a sin(x + φ): drag the task in the (φ, a) plane and the hypernetwork
 * generates the 49 weights of a small regressor for it, drawn as bars, and the function those weights compute.
 */
export function HyperSine() {
  const tk = useTokens()
  const { values, set } = useParams({ tasks: 64, points: 20, steps: 500, rate: 0.01, seed: 0 })
  const { values: task, set: setTask } = useParams({ a: 1.5, phase: 1 })
  const latest = useMemo<HyperInput>(() => ({ ...values }), [values])
  const settled = useSettled(latest)
  const stages = useMemo(
    () => [
      contentStage<undefined, HyperRun>({
        name: 'training',
        module: 'hypernetwork/hyper',
        fn: 'hyperRun',
        input: () => settled,
      }),
    ],
    [settled],
  )
  const job = useJob<HyperRun>({ stages, inputs: [settled] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = run === undefined || JSON.stringify(run.input) !== JSON.stringify(latest)
  const fade = stale ? 0.4 : 1

  // The trained networks rebuilt from their flat parameters.
  const nets = useMemo(() => {
    if (!run) return null
    const hyper = hyperNetwork(2, HIDDEN, LAYOUT, keyFromPath(run.input.seed, 63))
    const concat = mlp(CONCAT, { activation: () => new Tanh(), key: keyFromPath(run.input.seed, 64) })
    return {
      hyper,
      hyperParams: paramsFrom(hyper, run.hyper),
      concat,
      concatParams: paramsFrom(concat, run.concat),
    }
  }, [run])

  const curves = useMemo(() => {
    const truth = XS.map((x) => task.a * Math.sin(x + task.phase))
    if (!nets) return { truth, hyper: [] as number[], concat: [] as number[], weights: [] as number[] }
    const c = condition(task.a, task.phase)
    const g = generated(nets.hyper, nets.hyperParams, LAYOUT, c, XS)
    const concat = toFlat(nets.concat.apply(nets.concatParams, tensor(XS.map((x) => [...c, x]))) as Value)
    return { truth, hyper: g.ys, concat, weights: g.weights }
  }, [nets, task])

  const buildTasks = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(run
            ? [points([{ name: 'training tasks', x: run.tasks.phase, y: run.tasks.a, colour: tk.muted, size: 4 }])]
            : [lines([{ name: 'training', x: [], y: [], colour: tk.muted }])]),
        ],
        {
          figure: fig,
          x: { label: 'phase φ', limits: [PHASE[0] - 0.1, PHASE[1] + 0.1] },
          y: { label: 'amplitude a', limits: [AMPLITUDE[0] - 0.1, AMPLITUDE[1] + 0.1] },
        },
      ),
    [run, tk],
  )
  const buildFunction = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'task a sin(x + φ)',
              x: XS,
              y: curves.truth,
              colour: tk.muted,
              width: 1.5,
              dash: 'dashed' as const,
            },
            ...(curves.hyper.length > 0
              ? [
                  {
                    name: 'regressor with generated weights',
                    x: XS,
                    y: curves.hyper,
                    colour: tk.tab0,
                    width: 2.5,
                    opacity: fade,
                  },
                  {
                    name: 'one network on (a, φ, x)',
                    x: XS,
                    y: curves.concat,
                    colour: tk.tab1,
                    width: 1.5,
                    opacity: fade,
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'input x', limits: X_RANGE },
          y: { label: 'output y', limits: [-2.5, 2.5] },
        },
      ),
    [curves, fade, tk],
  )
  const buildWeights = useCallback(
    (fig: Figure) =>
      cartesian(
        curves.weights.length > 0
          ? [
              histogram(INDEX, {
                bins: INDEX.flatMap((k) => [k - 0.4, k + 0.4]),
                weights: curves.weights,
                name: 'generated weight',
                colour: tk.tab0,
                opacity: 0.85 * fade,
              }),
            ]
          : [lines([{ name: 'training', x: [], y: [], colour: tk.muted }])],
        {
          figure: fig,
          x: { label: 'weight index: W₁ (0–15), b₁ (16–31), w₂ (32–47), b₂ (48)', limits: [-1, LAYOUT.count] },
          y: { label: 'value' },
        },
      ),
    [curves, fade, tk],
  )

  const training = job.phase === 'running' ? 'training… ' + Math.round(100 * job.progress) + '%' : undefined

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A hypernetwork generates a regressor for each task"
      caption="Top left: the training tasks (grey) in the plane of phase φ and amplitude a; drag the black point to choose a task, inside or between them. Top right: the task's curve (dashed), the 1-16-1 tanh regressor whose weights the hypernetwork generates for it (blue), and, for comparison, one network that reads (a, φ, x) together (orange). Bottom: the 49 generated weights. Every task gets its own small network; the hypernetwork's parameters are shared by all of them. With few training tasks the generated regressors are poor between the tasks."
      controls={
        <>
          <NumberField
            label="training tasks"
            value={values.tasks}
            onChange={(v) => set({ tasks: v })}
            min={4}
            max={128}
            step={1}
            integer
            ladder={[8, 32, 64, 128]}
            slider={false}
          />
          <NumberField
            label="points per task"
            value={values.points}
            onChange={(v) => set({ points: v })}
            min={5}
            max={40}
            step={1}
            integer
            ladder={[10, 20, 40]}
            slider={false}
          />
          <NumberField
            label="training steps"
            value={values.steps}
            onChange={(v) => set({ steps: v })}
            min={50}
            max={2000}
            step={10}
            integer
            ladder={[200, 500, 1000]}
            slider={false}
          />
          <NumberField
            label="learning rate (Adam)"
            value={values.rate}
            onChange={(v) => set({ rate: v })}
            min={0.0005}
            max={0.05}
            step={0.0005}
            ladder={[0.003, 0.01, 0.03]}
            slider={false}
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={99}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'task', value: 'a = ' + formatNumber(task.a) + ', φ = ' + formatNumber(task.phase) },
        { label: 'hypernetwork parameters', value: training ?? (run ? String(run.hyper.length) : '…') },
        { label: 'held-out MSE, hypernetwork', value: run ? formatNumber(run.test.hyper) : '…' },
        { label: 'held-out MSE, one network', value: run ? formatNumber(run.test.concat) : '…' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 260}
          build={buildTasks}
          overlay={
            <DraggablePoints
              points={[[task.phase, task.a]]}
              constrain={inBox(PHASE, AMPLITUDE)}
              onChange={(pts) => {
                const p = pts[0]
                if (p) setTask({ phase: clamp(p[0], PHASE), a: clamp(p[1], AMPLITUDE) })
              }}
              colour={tk.fg}
              labels={['task (φ, a)']}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 260} build={buildFunction} />
      </div>
      <ResponsiveChart className="mt-4 min-w-0" aspect={720 / 200} build={buildWeights} />
    </FigureFrame>
  )
}
