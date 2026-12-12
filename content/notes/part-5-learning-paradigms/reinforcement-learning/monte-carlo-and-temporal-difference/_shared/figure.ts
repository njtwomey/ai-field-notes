/** Figure helpers shared by the Monte Carlo and TD notes. */
import { useState } from 'react'
import palette from '@design/palette.json'

/** The last finished result, kept on screen while a new one computes. */
export function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * Colours for an ordered family of curves (n = 1, 2, 4, … or λ = 0 … 1) from the sequential ramp: light to dark in
 * light mode (stops 3 to 12), dark to light in dark mode (stops 9 down to 0), so the first member is always the faintest.
 */
export function familyColours(count: number, mode: 'light' | 'dark'): string[] {
  const stops = palette.sequential
  const [from, to] = mode === 'light' ? [3, stops.length - 1] : [9, 0]
  return Array.from({ length: count }, (_, i) => {
    const at = count === 1 ? to : from + ((to - from) * i) / (count - 1)
    return stops[Math.round(at)]
  })
}
