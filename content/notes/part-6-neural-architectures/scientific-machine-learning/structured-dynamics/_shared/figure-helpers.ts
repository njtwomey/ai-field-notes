import { useState } from 'react'

/** Join several paths into one line series; NaN breaks the line between paths, so one legend entry covers them all. */
export function joinPaths(paths: readonly { readonly x: readonly number[]; readonly y: readonly number[] }[]) {
  const x: number[] = []
  const y: number[] = []
  for (const p of paths) {
    x.push(...p.x, Number.NaN)
    y.push(...p.y, Number.NaN)
  }
  return { x, y }
}

/** The last finished result of a job, kept on screen while the next one runs. */
export function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** Clamp a value into [low, high]. */
export const clamp = (v: number, low: number, high: number) => Math.min(high, Math.max(low, v))

/** Round a value to a step, for handles that snap. */
export const snap = (v: number, step: number) => Number((Math.round(v / step) * step).toFixed(6))

/** The shared trace player (site widgets), re-exported for this chapter's figures. */
export { pathTo, useTracePlayback } from '@/components/widgets/trace-playback'
