import { useState } from 'react'

/** The last finished result of a job, kept on screen while the next one runs. */
export function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** The status line of a stage job. */
export function jobStatus(job: { phase: string; progress?: number; error?: unknown }): string {
  if (job.phase === 'running') return `training… ${Math.round(100 * (job.progress ?? 0))}%`
  if (job.phase === 'error') return `failed: ${String(job.error)}`
  return 'ready'
}
