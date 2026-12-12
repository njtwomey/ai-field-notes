import { useState } from 'react'

/** The latest finished result of a `useJob`, kept on screen while the next job runs (a new job clears `result`). */
export function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}
