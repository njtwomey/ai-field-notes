/** React helpers shared by the recurrent-network figures. */
import { useState } from 'react'

/** The latest finished result of a job, held on screen while the next run computes. */
export function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}
