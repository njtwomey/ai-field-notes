/** Figure plumbing shared by the transformer notes: the last finished result of a job. */
import { useState } from 'react'

/**
 * The latest finished result of a job, held while the next one runs, so that a figure keeps showing its last result
 * instead of going blank.
 *
 * @param result - The job's result when it is done, else `undefined`.
 * @returns The current result, or the last one while a new one is computed.
 */
export function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}
