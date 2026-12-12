import { useCallback, useEffect, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, contours, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Choice,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { BoundaryActivation, BoundaryDataset, BoundaryInput, BoundaryRun } from './boundary.stage'

const DATASETS: { value: BoundaryDataset; label: string }[] = [
  { value: 'moons', label: 'two moons' },
  { value: 'circles', label: 'circles' },
  { value: 'xor', label: 'XOR' },
  { value: 'spirals', label: 'spirals' },
]
const ACTIVATIONS: { value: BoundaryActivation; label: string }[] = [
  { value: 'relu', label: 'ReLU' },
  { value: 'tanh', label: 'tanh' },
]

/** The value once it has stopped changing for `ms` milliseconds, so training follows a field when it settles. */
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

/**
 * A multilayer perceptron learning a two-dimensional classification set: the predicted probability of class 1 over the
 * plane and its 0.5 contour, the decision boundary, played back over training.
 */
export function DecisionBoundary() {
  const tk = useTokens()
  const { values, set } = useParams({
    dataset: 'moons' as BoundaryDataset,
    width: 16,
    depth: 2,
    activation: 'relu' as BoundaryActivation,
    steps: 400,
    rate: 0.02,
    seed: 0,
  })
  const latest = useMemo<BoundaryInput>(() => ({ ...values }), [values])
  const settled = useSettled(latest)
  const stages = useMemo(
    () => [
      contentStage<undefined, BoundaryRun>({
        name: 'training',
        module: 'multilayer-perceptron/boundary',
        fn: 'boundaryRun',
        input: () => settled,
      }),
    ],
    [settled],
  )
  const job = useJob<BoundaryRun>({ stages, inputs: [settled] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = run === undefined || JSON.stringify(run.input) !== JSON.stringify(latest)
  const checkpoints = run?.checkpoints ?? []

  const pb = usePlayback(Math.max(1, checkpoints.length), { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const shot = checkpoints[Math.min(pb.frame, checkpoints.length - 1)]

  const field = useMemo(() => {
    if (!run || !shot) return null
    const n = run.gx.length
    return run.gy.map((_, r) => shot.field.slice(r * n, (r + 1) * n))
  }, [run, shot])

  const build = useCallback(
    (fig: Figure) => {
      const layers = []
      if (run && field) {
        layers.push(
          heatmap(field, {
            x: run.gx,
            y: run.gy,
            ramp: [...palette.diverging.negative, ...palette.diverging.positive],
            range: [0, 1],
            label: 'P(class 1 | x)',
            opacity: stale ? 0.3 : 0.55,
          }),
          contours(field, { x: run.gx, y: run.gy, levels: [0.5], colour: tk.fg, labels: false }),
        )
        const pick = (c: number) => {
          const idx = run.data.label.flatMap((l, i) => (l === c ? [i] : []))
          return { x: idx.map((i) => run.data.x[i]), y: idx.map((i) => run.data.y[i]) }
        }
        layers.push(
          points([
            { name: 'class 0', ...pick(0), colour: tk.tab0, size: 5 },
            { name: 'class 1', ...pick(1), colour: tk.tab1, size: 5 },
          ]),
        )
      } else {
        layers.push(lines([{ name: 'training', x: [], y: [], colour: tk.muted }]))
      }
      const xl: [number, number] = run ? [run.gx[0], run.gx[run.gx.length - 1]] : [-1, 1]
      const yl: [number, number] = run ? [run.gy[0], run.gy[run.gy.length - 1]] : [-1, 1]
      return cartesian(layers, {
        figure: fig,
        aspect: 'equal',
        x: { label: 'x₁', limits: xl },
        y: { label: 'x₂', limits: yl },
      })
    },
    [run, field, stale, tk],
  )

  const training = job.phase === 'running' ? `training… ${Math.round(100 * job.progress)}%` : null
  const hidden = values.depth === 0 ? 'none (logistic regression)' : `${values.depth} × ${values.width}`

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A multilayer perceptron learns a decision boundary"
      playback={pb}
      caption="The background is the network's predicted probability of class 1 at each point of the plane (blue near 0, red near 1) and the black line is its 0.5 contour, the decision boundary. Play the run to watch the boundary bend as training proceeds. With no hidden layer the network is logistic regression and the boundary is a straight line. One hidden layer of a few ReLU units gives a boundary made of a few straight segments; more units and layers let it follow the moons, the rings and the spirals. Tanh units give smooth boundaries."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <Choice label="data" value={values.dataset} options={DATASETS} onChange={(v) => set({ dataset: v })} />
            <Choice
              label="activation"
              value={values.activation}
              options={ACTIVATIONS}
              onChange={(v) => set({ activation: v })}
            />
          </div>
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="hidden layers"
              value={values.depth}
              onChange={(v) => set({ depth: v })}
              min={0}
              max={4}
              step={1}
              integer
            />
            <NumberField
              label="units per hidden layer"
              value={values.width}
              onChange={(v) => set({ width: v })}
              min={1}
              max={64}
              step={1}
              integer
              ladder={[2, 4, 16, 64]}
            />
            <NumberField
              label="training steps"
              value={values.steps}
              onChange={(v) => set({ steps: v })}
              min={20}
              max={2000}
              step={10}
              integer
              ladder={[100, 400, 1000]}
              slider={false}
            />
            <NumberField
              label="learning rate (Adam)"
              value={values.rate}
              onChange={(v) => set({ rate: v })}
              min={0.001}
              max={0.5}
              step={0.001}
              ladder={[0.005, 0.02, 0.1]}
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
          </div>
          <Player
            controller={pb}
            stamp={(k) => training ?? `step ${checkpoints[k]?.step ?? 0} of ${run?.input.steps ?? values.steps}`}
          />
        </div>
      }
      readouts={[
        { label: 'hidden layers × units', value: hidden },
        { label: 'parameters', value: run ? `${run.parameters}` : '…' },
        { label: 'training loss', value: shot ? formatNumber(shot.loss) : '…' },
        { label: 'training accuracy', value: shot ? formatNumber(shot.accuracy) : '…' },
      ]}
    >
      <ResponsiveChart square build={build} />
    </FigureFrame>
  )
}
