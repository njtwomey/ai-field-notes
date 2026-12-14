import { useEffect, useState } from 'react'
import { usePlayback } from 'omai-render/react'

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

/**
 * A player over a precomputed path of `length` samples that plays in a few seconds whatever the length: a long path
 * advances `stride` samples per frame, a short one spends several frames per sample, so `frac` (in [0, 1)) places the
 * frame between sample `index` and the next. A new `trace` (any identity) pauses it and returns it to the first sample.
 * `sampleAt(frame)` is the fractional sample position of a frame, for the player's stamp.
 */
export function useTracePlayback(length: number, trace: unknown, frames = 240) {
  const span = Math.max(0, length - 1)
  const stride = Math.max(1, Math.ceil(span / (frames - 1)))
  const sub = span === 0 || stride > 1 ? 1 : Math.max(1, Math.floor((frames - 1) / span))
  const count = Math.floor(span / stride) * sub + 1
  const playback = usePlayback(count, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [trace, pause, seek])
  const sampleAt = (frame: number) => Math.min(span, (Math.min(Math.max(frame, 0), count - 1) / sub) * stride)
  const pos = sampleAt(playback.frame)
  const index = Math.floor(pos)
  return { playback, index, frac: pos - index, sampleAt }
}

/** A path up to sample `index`, then a point a fraction `frac` of the way to the next sample. */
export function pathTo(xs: readonly number[], index: number, frac = 0): number[] {
  const head = xs.slice(0, index + 1)
  if (frac > 0 && index + 1 < xs.length) head.push(xs[index] + frac * (xs[index + 1] - xs[index]))
  return head
}
