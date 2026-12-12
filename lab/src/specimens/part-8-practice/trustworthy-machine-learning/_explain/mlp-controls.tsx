/**
 * The Train / Stop row of the explanation pages' MLP: a button, a progress bar, a status line and (optionally) a
 * player over the checkpoints of the run on show.
 */
import type { ReactNode } from 'react'
import { Player } from 'omai-render/react'
import type { TrainedMlp } from './mlp'

export function MlpTrainRow({
  trained,
  stale,
  mlp,
  onTrain,
  note,
  player = true,
  extra,
}: {
  trained: boolean
  stale: boolean
  mlp: TrainedMlp
  onTrain: () => void
  note?: string
  player?: boolean
  extra?: ReactNode
}) {
  const { run, checkpoints } = mlp
  const step = checkpoints.at(-1)?.iteration ?? 0
  const status = !trained
    ? 'Not trained yet: press Train.'
    : run.error
      ? `failed: ${run.error}`
      : run.running
        ? 'training…'
        : run.stopped
          ? 'stopped before the end: press Retrain.'
          : stale
            ? 'Settings changed since this model was trained: press Retrain.'
            : `${step} steps${Number.isFinite(mlp.accuracy) ? ` · training accuracy ${(100 * mlp.accuracy).toFixed(1)}%` : ''}${note ? ` · ${note}` : ''}`
  return (
    <div className="flex w-full flex-col gap-2 text-xs">
      <div className="flex flex-wrap items-center gap-3">
        <button
          type="button"
          className={
            'rounded-md border px-3 py-1 font-medium ' +
            (run.running
              ? 'border-destructive text-destructive hover:bg-destructive/10'
              : !trained || stale || run.stopped
                ? 'border-primary bg-primary text-primary-foreground hover:bg-primary/90'
                : 'border-input hover:bg-muted')
          }
          onClick={run.running ? run.stop : onTrain}
        >
          {run.running ? 'Stop' : trained ? 'Retrain' : 'Train'}
        </button>
        {run.running && <progress className="h-1.5 w-40" value={mlp.done} max={1} />}
        <span
          className={!trained || stale || run.error ? 'text-amber-600 dark:text-amber-400' : 'text-muted-foreground'}
        >
          {status}
        </span>
        {extra}
      </div>
      {player && checkpoints.length > 0 && (
        <Player controller={mlp.playback} stamp={(p) => `checkpoint: step ${checkpoints[p]?.iteration ?? 0}`} />
      )}
    </div>
  )
}
