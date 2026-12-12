/**
 * Small figure helpers shared by the curiosities figures: a walk-through playback that keeps its place in the run
 * when the run's length changes, and readouts in titled groups.
 */
import { useEffect, useRef } from 'react'
import { type PlaybackController, type PlaybackOptions, usePlayback } from 'omai-render/react'

/**
 * Playback over `count` frames at 60 frames per second that keeps its place as a fraction of the run when `count`
 * changes (a new step size, a longer run), so a parameter change shows the same moment of the new run. Opens at
 * frame 0.
 */
export function useKeptPlayback(count: number, options: PlaybackOptions = {}): PlaybackController {
  const playback = usePlayback(count, { fps: 60, ...options })
  const { seek } = playback
  const shownAt = useRef({ frame: playback.frame, count })
  useEffect(() => {
    const last = shownAt.current
    if (last.count !== count) {
      const frame = last.count > 1 ? Math.round((last.frame / (last.count - 1)) * Math.max(0, count - 1)) : 0
      seek(frame)
      shownAt.current = { frame, count }
      return
    }
    shownAt.current = { frame: playback.frame, count }
  })
  return playback
}
