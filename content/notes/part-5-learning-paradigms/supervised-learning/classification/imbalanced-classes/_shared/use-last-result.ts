import { useState } from 'react'

/**
 * The last defined value of a job's result, kept on screen while the next job runs (`useJob` clears its result when
 * its inputs change).
 *
 * @param result - The job's result, undefined while it runs.
 * @returns The current result, or the previous one while there is none.
 */
export function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}
