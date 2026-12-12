/**
 * Small figure helpers shared by the curiosities figures: a walk-through playback that keeps its place in the run
 * when the run's length changes, and readouts in titled groups.
 */
import { type ReactNode, useEffect, useRef, useState } from 'react'
import {
  type PlaybackController,
  type PlaybackOptions,
  Readouts,
  type ReadoutItem,
  usePlayback,
} from 'omai-render/react'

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

/**
 * The value as it was when it last stopped changing for `ms` milliseconds, so a heavy computation runs once a drag or
 * a typed field comes to rest. Pass a memoised object so an unchanged value keeps its identity.
 */
export function useSettled<T>(value: T, ms = 200): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/** Readouts in titled groups, drawn under a figure's charts. */
export function ReadoutGroups({ groups }: { groups: readonly { title: ReactNode; items: readonly ReadoutItem[] }[] }) {
  return (
    <div className="flex flex-col gap-2">
      {groups.map((g, i) => (
        <div key={i}>
          <div className="mb-1 text-xs text-muted-foreground">{g.title}</div>
          <Readouts items={g.items} />
        </div>
      ))}
    </div>
  )
}
