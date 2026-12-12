import { useState } from 'react'

/** The last finished result of a job, kept on screen while a new one runs. */
export function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** The index of the entry of `values` nearest to `target`. */
export function nearestIndex(values: readonly number[], target: number): number {
  let best = 0
  values.forEach((v, k) => {
    if (Math.abs(v - target) < Math.abs(values[best] - target)) best = k
  })
  return best
}
