/** Small figure helpers shared by the notes of this sub-chapter. */
import { useState } from 'react'

/** The latest finished result, held while the next one is computed. */
export function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * A path in the (angle, angular velocity) plane with a gap (NaN) wherever the wrapped angle jumps by more than pi, so a
 * pendulum that passes the bottom is not drawn as a line across the plane.
 */
export function phasePath(theta: readonly number[], omega: readonly number[]): { x: number[]; y: number[] } {
  const x: number[] = []
  const y: number[] = []
  theta.forEach((th, i) => {
    if (i > 0 && Math.abs(th - theta[i - 1]) > Math.PI) {
      x.push(Number.NaN)
      y.push(Number.NaN)
    }
    x.push(th)
    y.push(omega[i])
  })
  return { x, y }
}
