import { useEffect, useMemo, useState } from 'react'
import { FigureFrame, NumberField, Select, useJob, useParams } from 'omai-render/react'
import { contentStage } from '@/workers/stage'
import type { Backbone, RunResult } from '../_shared/continual'
import { AccuracyMatrix, percent, points100 } from '../_shared/AccuracyMatrix'

type Runs = { head: RunResult; replay: RunResult; ncm: RunResult; joint: RunResult }

const BACKBONES: { value: Backbone; label: string }[] = [
  { value: 'supervised', label: 'network pretrained on held-out digits' },
  { value: 'pca', label: 'PCA of held-out digits (20 components)' },
  { value: 'random', label: 'random tanh layer (128 units)' },
  { value: 'pixels', label: 'raw pixels' },
]

/** The last value that was defined, kept while a new one is computed. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState(result)
  useEffect(() => {
    if (result !== undefined) setHeld(result)
  }, [result])
  return result ?? held
}

/** Class-incremental split digits on a frozen backbone: a trained head, the head with replay, and class means. */
export function FrozenBackbone() {
  const { values, set } = useParams({
    backbone: 'supervised' as Backbone,
    memory: 2,
    epochs: 10,
    rate: 0.01,
    seed: 1,
  })
  const { backbone, memory, epochs, rate, seed } = values
  const stages = useMemo(
    () => [
      contentStage<undefined, Runs>({
        name: 'training the heads on five tasks',
        module: 'continual-learning/_shared/continual-runs',
        fn: 'frozenRuns',
        input: () => ({ backbone, memory, epochs, rate, seed }),
      }),
    ],
    [backbone, memory, epochs, rate, seed],
  )
  const job = useJob<Runs>({ stages, inputs: [stages] })
  const runs = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Continual learning on a frozen backbone"
      caption="The 8×8 handwritten digits arrive in five class-incremental tasks of two digits each; 30% of every class is held out of the stream as a pretraining pool. A frozen feature map is fitted on that pool before the stream starts: the hidden layer of a 64-64-10 tanh network trained on its labels (omai-engine mlp and fit; the pool holds all ten digits, as an ImageNet backbone has seen most classes of a split CIFAR stream), its top 20 principal components (pca, labels unused), a random untrained layer, or the raw pixels. On the frozen features, a linear softmax head is trained on each task in turn (Adam, minibatches of 32), the same head is trained with a replay memory, or each class is represented by the mean of its training features (nearestCentroid, fitted once per task) and a test example goes to the nearest mean. Each matrix cell is the test accuracy (%) on the column's task after the row's task. With the pretrained network (seed 1) ACC is 62% for the head, 94% with replay of two examples per class and 95% for the class means, against 98% for a head trained on all tasks at once; on raw pixels the same numbers are 17%, 55%, 90% and 95%. Class means never change once computed; their small negative BWT comes from later classes whose means lie nearer to some old test examples."
      controls={
        <>
          <Select
            label="frozen backbone"
            value={backbone}
            options={BACKBONES}
            onChange={(v) => set({ backbone: v as Backbone })}
          />
          <NumberField
            label="replay memory per class"
            value={memory}
            onChange={(v) => set({ memory: v })}
            min={1}
            max={20}
            step={1}
            integer
            ladder={[1, 2, 5, 10]}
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
        { label: 'linear head: ACC', value: percent(runs?.head.acc) },
        { label: 'BWT', value: points100(runs?.head.bwt) },
        { label: 'with replay: ACC', value: percent(runs?.replay.acc) },
        { label: 'BWT', value: points100(runs?.replay.bwt) },
        { label: 'class means: ACC', value: percent(runs?.ncm.acc) },
        { label: 'BWT', value: points100(runs?.ncm.bwt) },
        { label: 'joint head: ACC', value: percent(runs?.joint.acc) },
      ]}
    >
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
        <AccuracyMatrix matrix={runs?.head.matrix} title="linear head" stale={stale} />
        <AccuracyMatrix matrix={runs?.replay.matrix} title={`head, replay ${memory} per class`} stale={stale} />
        <AccuracyMatrix matrix={runs?.ncm.matrix} title="nearest class mean" stale={stale} />
      </div>
    </FigureFrame>
  )
}
