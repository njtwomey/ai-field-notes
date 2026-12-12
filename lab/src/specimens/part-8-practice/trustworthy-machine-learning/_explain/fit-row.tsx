/**
 * The Train / Stop row of the explanation pages whose models are fitted on demand (not the MLP, which has
 * `MlpTrainRow`): a button, a progress bar while a worker runs, and a status line.
 */
export function FitRow({
  label,
  fitted,
  stale,
  running = false,
  progress,
  onFit,
  onStop,
  status,
  again = 'Refit',
  waiting = 'Not fitted yet: press Train.',
  changed = 'Settings changed since the fit: press Refit.',
  error,
}: {
  label: string
  fitted: boolean
  stale: boolean
  running?: boolean
  /** The share done while running, from 0 to 1. */
  progress?: number
  onFit: () => void
  onStop?: () => void
  status: string
  again?: string
  waiting?: string
  changed?: string
  error?: string | null
}) {
  const attention = !fitted || stale || Boolean(error)
  return (
    <div className="flex w-full flex-col gap-1.5 text-xs">
      <span className="font-medium text-muted-foreground">{label}</span>
      <div className="flex flex-wrap items-center gap-3">
        <button
          type="button"
          className={
            'rounded-md border px-3 py-1 font-medium ' +
            (running && onStop
              ? 'border-destructive text-destructive hover:bg-destructive/10'
              : !fitted || stale
                ? 'border-primary bg-primary text-primary-foreground hover:bg-primary/90'
                : 'border-input hover:bg-muted')
          }
          onClick={running && onStop ? onStop : onFit}
        >
          {running && onStop ? 'Stop' : fitted ? again : 'Train'}
        </button>
        {running && progress !== undefined && <progress className="h-1.5 w-40" value={progress} max={1} />}
        <span className={attention ? 'text-amber-600 dark:text-amber-400' : 'text-muted-foreground'}>
          {!fitted ? waiting : error ? `failed: ${error}` : stale ? changed : status}
        </span>
      </div>
    </div>
  )
}
