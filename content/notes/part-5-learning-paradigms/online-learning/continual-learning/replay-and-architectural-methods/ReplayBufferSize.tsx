import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { contentStage } from '@/workers/stage'
import type { RunResult } from '../_shared/continual'
import { AccuracyMatrix, percent, points100 } from '../_shared/AccuracyMatrix'

type Sweep = { memories: number[]; runs: RunResult[]; joint: RunResult }

const MEMORIES = [0, 1, 2, 5, 10, 20]

/** The last value that was defined, kept while a new one is computed. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState(result)
  useEffect(() => {
    if (result !== undefined) setHeld(result)
  }, [result])
  return result ?? held
}

/** The memory size of the grid nearest to a value. */
const nearest = (v: number): number =>
  MEMORIES.reduce((best, m) => (Math.abs(m - v) < Math.abs(best - v) ? m : best), MEMORIES[0] ?? 0)

/** Class-incremental split digits with experience replay: final accuracy against the memory per class. */
export function ReplayBufferSize() {
  const t = useTokens()
  const { values, set } = useParams({ memory: 5, epochs: 10, rate: 0.01, seed: 1 })
  const { memory, epochs, rate, seed } = values
  const stages = useMemo(
    () => [
      contentStage<undefined, Sweep>({
        name: 'training seven networks on five tasks',
        module: 'continual-learning/_shared/continual-runs',
        fn: 'replaySweep',
        input: () => ({ memories: MEMORIES, hidden: 64, epochs, rate, seed }),
      }),
    ],
    [epochs, rate, seed],
  )
  const job = useJob<Sweep>({ stages, inputs: [stages] })
  const sweep = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'
  const selected = sweep?.runs[MEMORIES.indexOf(memory)]

  const build = useCallback(
    (fig: Figure) => {
      const xs = sweep ? sweep.memories : []
      const acc = sweep ? sweep.runs.map((r) => r.acc) : []
      const forgetting = sweep ? sweep.runs.map((r) => -r.bwt) : []
      const joint = sweep ? [sweep.joint.acc, sweep.joint.acc] : []
      return cartesian(
        [
          lines([
            { name: 'final average accuracy (ACC)', x: xs, y: acc, colour: t.tab0, width: 2 },
            { name: 'forgetting (−BWT)', x: xs, y: forgetting, colour: t.tab1, width: 2 },
            {
              name: 'joint training, ACC',
              x: sweep ? [0, 20] : [],
              y: joint,
              colour: t.fg,
              dash: 'dashed',
              width: 1,
            },
          ]),
          ...(sweep
            ? [
                points([
                  { x: xs, y: acc, colour: t.tab0, size: 6 },
                  { x: xs, y: forgetting, colour: t.tab1, size: 6 },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'replay memory per class (examples)', limits: [0, 20] },
          y: { label: 'share of test examples', limits: [0, 1] },
        },
      )
    },
    [sweep, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="How much memory replay needs"
      caption="A 64-64-10 tanh network (omai-engine mlp, trained by fit with Adam, minibatches of 32) learns the 8×8 handwritten digits in five class-incremental tasks of two digits each, predicting among all ten. After each task the memory keeps a fixed number of random training examples of each of its classes; on later tasks every step adds the cross-entropy on the whole memory to that of the minibatch. Left: final average accuracy ACC and forgetting −BWT at six memory sizes, with joint training on all tasks seen so far (dashed) as the reference. Right: the accuracy matrix (%) at the chosen size; drag the vertical line or type a size. At the defaults (seed 1) ACC is 20% without memory, 53% with one example per class, 81% with five and 93% with ten, against 97% for joint training. Ten per class is 100 stored images, 8% of the training set."
      controls={
        <>
          <NumberField
            label="memory per class (shown matrix)"
            value={memory}
            onChange={(v) => set({ memory: nearest(v) })}
            min={0}
            max={20}
            step={1}
            integer
            ladder={MEMORIES}
          />
          <NumberField
            label="epochs per task"
            value={epochs}
            onChange={(v) => set({ epochs: v })}
            min={1}
            max={50}
            step={1}
            integer
            ladder={[5, 10, 20]}
          />
          <NumberField
            label="learning rate"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.0005}
            max={0.1}
            step={0.0005}
            ladder={[0.003, 0.01, 0.03]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} step={1} integer />
        </>
      }
      readouts={[
        { label: `ACC, ${memory} per class`, value: percent(selected?.acc) },
        { label: 'BWT', value: points100(selected?.bwt) },
        { label: 'joint training: ACC', value: percent(sweep?.joint.acc) },
      ]}
    >
      <div className="grid grid-cols-1 items-start gap-2 sm:grid-cols-[3fr_2fr]">
        <ResponsiveChart
          aspect={720 / 420}
          build={build}
          overlay={
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={memory}
              onChange={(x) => set({ memory: nearest(x) })}
              min={0}
              max={20}
              step={1}
              label="memory per class"
            />
          }
        />
        <AccuracyMatrix matrix={selected?.matrix} title={`${memory} per class`} stale={stale} />
      </div>
    </FigureFrame>
  )
}
