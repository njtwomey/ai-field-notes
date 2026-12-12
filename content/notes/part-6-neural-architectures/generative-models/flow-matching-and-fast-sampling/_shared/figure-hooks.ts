import { useState } from 'react'

/** The last finished result of a job, kept on screen while the next one runs. */
export function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** The readouts that show a stage job's progress or failure (none when it is done). */
export function jobReadouts(job: {
  phase: string
  progress?: number
  error?: unknown
}): { label: string; value: string }[] {
  if (job.phase === 'running') return [{ label: 'training', value: `${Math.round(100 * (job.progress ?? 0))}%` }]
  if (job.phase === 'error') return [{ label: 'error', value: String(job.error) }]
  return []
}
