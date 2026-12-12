import { useState } from 'react'

/** The latest finished result, kept while a new run computes (undefined until the first one finishes). */
export function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}
