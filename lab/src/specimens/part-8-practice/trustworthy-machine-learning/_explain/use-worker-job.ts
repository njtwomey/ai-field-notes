/**
 * A one-stage worker job for the explanation pages that fit on demand: it runs while its input is not null, reruns
 * whenever its inputs change, and holds the last finished result while a new one runs.
 */
import { useMemo, useState } from 'react'
import { workerStage } from 'omai-render/producer'
import { useJob } from 'omai-render/react'

export function useWorkerJob<I, R>(
  createWorker: () => Worker,
  name: string,
  input: I | null,
  inputs: readonly unknown[],
  initial: R,
) {
  const stages = useMemo(
    () => [workerStage<unknown, R>({ name, createWorker, input: () => input })],
    // eslint-disable-next-line react-hooks/exhaustive-deps -- the stage is made of the inputs
    inputs,
  )
  const job = useJob<R>({ stages, inputs, active: input !== null })
  const [held, setHeld] = useState(initial)
  const result = job.phase === 'done' ? job.result : undefined
  if (result !== undefined && result !== held) setHeld(result)
  return {
    value: result ?? held,
    /** A newer result is on its way. */
    stale: job.phase === 'running',
    running: job.phase === 'running',
    progress: job.phase === 'done' ? 1 : job.progress,
    error: job.error === undefined ? null : String(job.error),
  }
}
