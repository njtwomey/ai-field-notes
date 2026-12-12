import { useState } from 'react'

/** The last finished result of a job, kept on screen while the next one runs. */
export function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** Flattened [N, E, S, W] arrows, four per cell, as the rows worldView draws. */
export const arrowRows = (flat: readonly number[], cells: number) =>
  Array.from({ length: cells }, (_, c) => flat.slice(4 * c, 4 * c + 4))
