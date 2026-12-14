import { useEffect } from 'react'
import { usePlayback } from 'omai-render/react'

/**
 * A player over a precomputed trace of `length` samples that plays in a few seconds whatever the length: a long trace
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
  return { playback, index, frac: pos - index, pos, sampleAt }
}

/** The values of a trace up to sample `index`, then a value a fraction `frac` of the way to the next sample. */
export function pathTo(xs: readonly number[], index: number, frac = 0): number[] {
  const head = xs.slice(0, index + 1)
  if (frac > 0 && index + 1 < xs.length) head.push(xs[index] + frac * (xs[index + 1] - xs[index]))
  return head
}

/** The value of a trace at the fractional position `pos`, interpolated linearly between samples. */
export function valueAt(xs: readonly number[], pos: number): number {
  const i = Math.max(0, Math.min(xs.length - 1, Math.floor(pos)))
  const f = pos - i
  return f > 0 && i + 1 < xs.length ? xs[i] + f * (xs[i + 1] - xs[i]) : (xs[i] ?? Number.NaN)
}
