/**
 * Train / Stop for any training run on demand: nothing trains until Train is pressed; the settings current at that
 * press are the run's; a changed setting marks the run as stale until Retrain. `useTrainedRun` (its own file) holds
 * that state and runs the job; `TrainControls` draws the button, a progress bar and the status line, with a page's extra
 * buttons (presets) beside.
 */
import type { ReactNode } from 'react'
import type { TrainedRun } from './useTrainedRun'

export type TrainControlsProps = {
  run: TrainedRun<unknown, unknown>
  /** Fraction of the run done, 0 … 1 (default the job's own progress). */
  progress?: number
  /** Where the run is, e.g. "1200 / 2000 steps". */
  progressText: string
  /** Buttons beside Train (presets). */
  actions?: ReactNode
  label?: ReactNode
}

const BUTTON = 'inline-flex h-7 items-center rounded-md border px-3 text-xs font-medium'

/** The Train / Retrain / Stop row with a progress bar and the run's status. */
export function TrainControls({ run: r, progress, progressText, actions, label = 'train' }: TrainControlsProps) {
  const { run, trained, stale } = r
  const done = Math.min(1, Math.max(0, progress ?? run.progress))
  const attention = trained === null || stale
  return (
    <div role="group" aria-label={typeof label === 'string' ? label : undefined} className="flex flex-col gap-1">
      <div className="text-xs text-muted-foreground">{label}</div>
      <div className="flex flex-wrap items-center gap-3">
        {run.running ? (
          <button
            type="button"
            aria-label="Stop"
            onClick={run.stop}
            className={`${BUTTON} border-destructive text-destructive hover:bg-destructive/10`}
          >
            Stop
          </button>
        ) : (
          <button
            type="button"
            aria-label="Train"
            onClick={r.train}
            className={`${BUTTON} ${
              attention
                ? 'border-primary bg-primary text-primary-foreground hover:bg-primary/90'
                : 'border-input hover:bg-muted'
            }`}
          >
            {trained === null ? 'Train' : 'Retrain'}
          </button>
        )}
        {actions}
        <div className="h-1.5 w-40 overflow-hidden rounded bg-muted" aria-busy={run.running}>
          <div className="h-full bg-primary" style={{ width: `${100 * done}%` }} />
        </div>
        <span
          className={`text-xs ${run.error ? 'text-destructive' : attention ? 'font-medium text-foreground' : 'text-muted-foreground'}`}
        >
          {trained === null
            ? 'Not trained yet: choose the settings, then press Train.'
            : run.error
              ? `failed: ${run.error}`
              : stale
                ? `Settings changed since this run (${progressText} shown): press Retrain to train with them.`
                : run.stopped
                  ? `stopped at ${progressText}`
                  : `${progressText}${run.running ? '…' : ''}`}
        </span>
      </div>
    </div>
  )
}
