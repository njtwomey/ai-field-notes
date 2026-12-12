/**
 * `useTrainedRun(settings, makeStages)`: a training run on demand, as omai-render `useJob` stages built from the
 * settings current when Train is pressed (a `workerStage` for a run in a worker, or any `JobStage`); a changed setting
 * marks the run as stale until Retrain, and the last finished result stays on show while the next run computes. Drawn
 * by `TrainControls`.
 */
import { useMemo, useState } from 'react'
import { useJob, type JobStage } from 'omai-render/react'

/** Where the run is: running or not, its progress, its error, the result on show, and how to stop it. */
export type RunStatus<T> = {
  readonly running: boolean
  /** The share of the running job done, 0 … 1 (1 once a run has finished). */
  readonly progress: number
  readonly error: string | undefined
  /** The last finished run's result (kept while the next one computes). */
  readonly result: T | undefined
  /** Stop was pressed before the run finished. */
  readonly stopped: boolean
  /** Cancel the running job (the result on show stays). */
  readonly stop: () => void
}

export type TrainedRun<S, T> = {
  /** The settings of the run pressed for last (null before the first Train). */
  readonly trained: S | null
  /** The settings changed since that run was started. */
  readonly stale: boolean
  readonly run: RunStatus<T>
  /** Start a run with the current settings. */
  readonly train: () => void
}

/**
 * A run of the stages `makeStages(settings)` builds from the settings at the moment Train is pressed. `settings` must be
 * plain data (compared as JSON). Pressing Train again, with the same settings or new ones, starts a fresh run.
 */
export function useTrainedRun<S, T>(settings: S, makeStages: (settings: S) => readonly JobStage[]): TrainedRun<S, T> {
  const [requested, setRequested] = useState<{ settings: S } | null>(null)
  const [stopped, setStopped] = useState(false)
  // A fresh object per press, so pressing again with the same settings reruns.
  // oxlint-disable-next-line react-hooks/exhaustive-deps -- the stages follow the press, not the builder's identity
  const stages = useMemo(() => (requested === null ? [] : makeStages(requested.settings)), [requested])
  const job = useJob<T>({ stages, inputs: [requested], active: requested !== null && !stopped })
  const [shown, setShown] = useState<{ result: T } | null>(null)
  if (requested !== null && job.phase === 'done' && job.result !== undefined && shown?.result !== job.result)
    setShown({ result: job.result })
  const running = requested !== null && !stopped && job.phase === 'running'
  return {
    trained: requested?.settings ?? null,
    stale: requested !== null && JSON.stringify(requested.settings) !== JSON.stringify(settings),
    run: {
      running,
      progress: running ? job.progress : shown !== null && !stopped ? 1 : 0,
      error: job.phase === 'error' ? String(job.error ?? 'failed') : undefined,
      result: shown?.result,
      stopped,
      stop: () => setStopped(true),
    },
    train: () => {
      setStopped(false)
      setRequested({ settings })
    },
  }
}
