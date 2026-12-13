import { useEffect, useMemo, useState } from 'react'
import { FigureFrame, NumberField, useJob, useParams, Select } from 'omai-render/react'
import { contentStage } from '@/workers/stage'
import type { RunResult, Scenario } from '../_shared/continual'
import { AccuracyMatrix, percent, points100 } from '../_shared/AccuracyMatrix'

type Runs = { finetune: RunResult; ewc: RunResult }

const SCENARIOS: { value: Scenario; label: string }[] = [
  { value: 'domain', label: 'domain-incremental (permuted digits)' },
  { value: 'task', label: 'task-incremental (split digits)' },
  { value: 'class', label: 'class-incremental (split digits)' },
]

/** The last value that was defined, kept while a new one is computed. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState(result)
  useEffect(() => {
    if (result !== undefined) setHeld(result)
  }, [result])
  return result ?? held
}

/** Accuracy matrices of plain fine-tuning and online EWC on a stream of five digit tasks. */
export function EwcAccuracyMatrix() {
  const { values, set } = useParams({
    scenario: 'domain' as Scenario,
    lambda: 10,
    epochs: 10,
    rate: 0.01,
    seed: 1,
  })
  const { scenario, lambda, epochs, rate, seed } = values
  const stages = useMemo(
    () => [
      contentStage<undefined, Runs>({
        name: 'training two networks on five tasks',
        module: 'continual-learning/_shared/continual-runs',
        fn: 'regularisationRuns',
        input: () => ({ scenario, lambda, hidden: 64, epochs, rate, seed }),
      }),
    ],
    [scenario, lambda, epochs, rate, seed],
  )
  const job = useJob<Runs>({ stages, inputs: [stages] })
  const runs = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Fine-tuning against elastic weight consolidation"
      caption="A 64-64-10 tanh network (omai-engine mlp, trained by fit with Adam, minibatches of 32) learns five tasks made from the 8×8 handwritten digits, one after another. Each cell is the test accuracy (%) on the task of its column after training on the task of its row: the diagonal is the task just learnt, the lower triangle the old tasks. Domain-incremental: every task is all ten digits with the 64 pixels shuffled by a fixed permutation of its own (permuted digits, after permuted MNIST). Task- and class-incremental: five tasks of two digits each, predicted among the task's two output units or among all ten. Online EWC adds $(\lambda/2) \sum_i F_i (\theta_i - \theta^*_i)^2$, with $F$ the running sum of each task's diagonal Fisher (labels sampled from the model on 200 training rows) and $\theta^*$ the weights after the last task. At the defaults (domain-incremental, $\lambda = 10$, seed 1) the final average accuracy ACC is 49% for fine-tuning and 69% for EWC. At $\lambda = 1000$ EWC keeps the first task at 92% but learns tasks 3 to 5 to only 46%, 17% and 19%. In the task-incremental stream both stay near 99%: two-digit tasks with their own output units leave little to forget. In the class-incremental stream both end at 20%, with every old task at 0%."
      controls={
        <>
          <Select
            label="scenario"
            value={scenario}
            options={SCENARIOS}
            onChange={(v) => set({ scenario: v as Scenario })}
          />
          <NumberField
            label="penalty strength $\lambda$"
            value={lambda}
            onChange={(v) => set({ lambda: v })}
            min={0.1}
            max={10000}
            log
            ladder={[1, 10, 100, 1000]}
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
        { label: 'fine-tuning: ACC', value: percent(runs?.finetune.acc) },
        { label: 'BWT', value: points100(runs?.finetune.bwt) },
        { label: 'EWC: ACC', value: percent(runs?.ewc.acc) },
        { label: 'BWT', value: points100(runs?.ewc.bwt) },
      ]}
    >
      <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
        <AccuracyMatrix matrix={runs?.finetune.matrix} title="fine-tuning" stale={stale} />
        <AccuracyMatrix matrix={runs?.ewc.matrix} title={`online EWC, λ = ${lambda}`} stale={stale} />
      </div>
    </FigureFrame>
  )
}
