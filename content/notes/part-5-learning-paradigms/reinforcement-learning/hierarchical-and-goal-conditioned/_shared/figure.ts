/** Small figure helpers shared by the notes of this sub-chapter. */
import { useState } from 'react'

/** The latest finished result, held while the next one is computed. */
export function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** Means of consecutive blocks of `size` values (the last block may be shorter). */
export function blockMeans(values: readonly number[], size: number): number[] {
  const out: number[] = []
  for (let i = 0; i < values.length; i += size) {
    const block = values.slice(i, i + size)
    out.push(block.reduce((a, b) => a + b, 0) / Math.max(1, block.length))
  }
  return out
}
