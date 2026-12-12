/**
 * A training run on demand in a page's own worker, for the part-6 showcases: nothing runs until Train is pressed;
 * the settings of that moment are the run's, a changed setting marks the run on show as stale, and the last finished
 * run stays on show while the next one computes. The worker answers a `workerStage` (`serveStage` on its side) with
 * the share of the run done as progress.
 */
import { useMemo, useState, type ReactNode } from 'react'
import { workerStage } from 'omai-render/producer'
import { useJob } from 'omai-render/react'

/** A run on show: the settings it was trained with and its result. */
export type Shown<S, R> = { readonly settings: S; readonly result: R }

/** The state of a run on demand (see {@link useWorkerRun}). */
export type WorkerRun<S, R> = {
  readonly running: boolean
  /** The share of the running job done, 0 … 1. */
  readonly progress: number
  readonly error: string | undefined
  /** The last finished run, or null before the first. */
  readonly shown: Shown<S, R> | null
  /** The settings differ from those of the run on show. */
  readonly stale: boolean
  /** Start a run with the current settings. */
  readonly train: () => void
  /** Cancel the running job (the run on show stays). */
  readonly stop: () => void
}

/**
 * A run of `input(settings)` in a fresh worker from `createWorker` (terminated when the run is replaced or stopped).
 * `settings` must be plain data (compared as JSON).
 */
export function useWorkerRun<S, R>(
  settings: S,
  input: (s: S) => unknown,
  createWorker: () => Worker,
  name = 'training',
): WorkerRun<S, R> {
  const [requested, setRequested] = useState<{ settings: S } | null>(null)
  const stages = useMemo(
    () =>
      requested === null
        ? []
        : [workerStage<unknown, R>({ name, createWorker, input: () => input(requested.settings) })],
    // oxlint-disable-next-line react-hooks/exhaustive-deps -- the job follows the press, not the builders' identity
    [requested],
  )
  const job = useJob<R>({ stages, inputs: [requested], active: requested !== null })
  const [shown, setShown] = useState<Shown<S, R> | null>(null)
  if (requested !== null && job.phase === 'done' && job.result !== undefined && shown?.result !== job.result)
    setShown({ settings: requested.settings, result: job.result })
  return {
    running: requested !== null && job.phase === 'running',
    progress: job.progress,
    error: job.phase === 'error' ? String(job.error ?? 'failed') : undefined,
    shown,
    stale: shown !== null && JSON.stringify(shown.settings) !== JSON.stringify(settings),
    train: () => setRequested({ settings }),
    stop: () => setRequested(null),
  }
}

/** The Train (or Stop) button, a progress bar while running, and a status line. */
export function TrainBar({
  run,
  status,
  label = 'Train',
  actions,
}: {
  run: Pick<WorkerRun<unknown, unknown>, 'running' | 'progress' | 'stale' | 'train' | 'stop' | 'error' | 'shown'>
  status: string
  label?: string
  /** Buttons or controls beside Train (presets). */
  actions?: ReactNode
}) {
  const fresh = run.shown === null || run.stale
  return (
    <div className="flex w-full flex-wrap items-center gap-3 text-xs">
      <button
        type="button"
        aria-label={run.running ? 'Stop' : label}
        className={`rounded-md border px-3 py-1 font-medium ${
          run.running
            ? 'border-destructive text-destructive hover:bg-destructive/10'
            : fresh
              ? 'border-primary bg-primary text-primary-foreground hover:bg-primary/90'
              : 'border-input hover:bg-muted'
        }`}
        onClick={run.running ? run.stop : run.train}
      >
        {run.running ? 'Stop' : run.shown ? `Re${label.toLowerCase()}` : label}
      </button>
      {actions}
      <div className="h-1.5 w-40 overflow-hidden rounded bg-muted" aria-busy={run.running}>
        <div
          className="h-full bg-primary"
          style={{ width: `${100 * Math.min(1, Math.max(0, run.running ? run.progress : run.shown ? 1 : 0))}%` }}
        />
      </div>
      <span className={run.error ? 'text-destructive' : fresh ? 'text-foreground' : 'text-muted-foreground'}>
        {run.error
          ? `failed: ${run.error}`
          : run.shown === null && !run.running
            ? 'Not trained yet: choose the settings, then press Train.'
            : run.stale && !run.running
              ? `Settings changed since this run (${status}): press ${run.shown ? 'Re' + label.toLowerCase() : label} to train with them.`
              : status}
      </span>
    </div>
  )
}
