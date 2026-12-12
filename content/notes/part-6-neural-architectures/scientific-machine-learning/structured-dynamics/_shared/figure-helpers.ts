import { useEffect, useState } from 'react'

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

/**
 * The value once it has stopped changing for `ms` milliseconds: a handle being dragged updates the drawing at once,
 * and the worker job that depends on it starts when the drag rests.
 */
export function useSettled<T>(value: T, ms = 150): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const timer = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(timer)
  }, [value, ms])
  return settled
}

/** Clamp a value into [low, high]. */
export const clamp = (v: number, low: number, high: number) => Math.min(high, Math.max(low, v))

/** Round a value to a step, for handles that snap. */
export const snap = (v: number, step: number) => Number((Math.round(v / step) * step).toFixed(6))
