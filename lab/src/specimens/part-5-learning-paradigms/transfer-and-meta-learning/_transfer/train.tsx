/**
 * The transfer page's Train / Stop control: a run starts only when Train is pressed, with the settings of that
 * moment, in the page's worker (`transfer.worker.ts`); the last finished run stays on show while the next one computes.
 */
import { useState } from 'react'
import { workerStage } from 'omai-render/producer'
import { useJob, TrainControls } from 'omai-render/react'
import type { TransferTask } from './transfer.worker'

const createWorker = () => new Worker(new URL('./transfer.worker.ts', import.meta.url), { type: 'module' })

/** A run made on demand: `train` snapshots the settings, `stop` cancels; `shown` is the last finished run. */
export function useTrainedRun<S, R>(settings: S, task: (s: S) => TransferTask, name: string) {
  const [trained, setTrained] = useState<S | null>(null)
  const job = useJob<R>({
    inputs: [trained],
    active: trained !== null,
    stages: [workerStage<unknown, R>({ name, createWorker, input: () => task(trained as S) })],
  })
  const [shown, setShown] = useState<{ settings: S; result: R } | null>(null)
  if (trained !== null && job.result !== undefined && shown?.result !== job.result)
    setShown({ settings: trained, result: job.result })
  return {
    running: job.phase === 'running',
    progress: job.progress,
    error: job.error,
    shown,
    /** Whether the settings differ from those of the run on show. */
    stale: shown !== null && JSON.stringify(shown.settings) !== JSON.stringify(settings),
    train: () => setTrained({ ...settings }),
    stop: () => setTrained(null),
  }
}

/** The Train (or Stop) button, a progress bar while running, and a status line. */
export function TrainBar({
  run,
  label = 'Train',
  status,
}: {
  run: { running: boolean; progress: number; stale: boolean; train: () => void; stop: () => void; error: unknown }
  label?: string
  status: string
}) {
  return (
    <TrainControls
      className="text-xs"
      onTrain={run.train}
      onStop={run.stop}
      running={run.running}
      label={label}
      progress={run.running ? run.progress : undefined}
      status={`${run.error ? String(run.error) : status}${run.stale && !run.running ? ` · settings changed: press ${label} to rerun` : ''}`}
    />
  )
}
