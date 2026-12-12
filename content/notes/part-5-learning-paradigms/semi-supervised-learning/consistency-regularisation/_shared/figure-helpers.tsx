import { useEffect, useState } from 'react'
import { usePlayback, type PlaybackController } from 'omai-render/react'

// Copied from operator-learning/_shared/figure-helpers.tsx (useSlicedRun), so that this chapter does not import from
// another chapter's folder.

/** Milliseconds of work per slice, so the page stays responsive while a run fills in. */
const SLICE = 25

/**
 * Runs a generator of checkpoints in short slices between frames and returns the checkpoints so far, keyed to the
 * setup that started it: a new setup restarts the run.
 */
export function useSlicedRun<S, C>(setup: S, run: (setup: S) => Generator<C>) {
  const [state, setState] = useState<{ setup: S; checkpoints: C[]; done: boolean }>({
    setup,
    checkpoints: [],
    done: false,
  })
  useEffect(() => {
    const it = run(setup)
    const checkpoints: C[] = []
    let timer = 0
    const slice = () => {
      const start = performance.now()
      let done = false
      while (performance.now() - start < SLICE) {
        const next = it.next()
        if (next.done) {
          done = true
          break
        }
        checkpoints.push(next.value)
      }
      setState({ setup, checkpoints: [...checkpoints], done })
      if (!done) timer = window.setTimeout(slice, 0)
    }
    timer = window.setTimeout(slice, 0)
    return () => window.clearTimeout(timer)
  }, [setup, run])
  return state.setup === setup ? state : { setup, checkpoints: [] as C[], done: false }
}

/**
 * A player over a run's checkpoints, back at checkpoint 0 (and paused) whenever the setup changes; `at` is the
 * checkpoint shown, clamped to those computed so far.
 */
export function useCheckpointPlayer<S>(setup: S, count: number): { playback: PlaybackController; at: number } {
  const playback = usePlayback(Math.max(1, count))
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [setup, pause, seek])
  return { playback, at: Math.min(playback.frame, Math.max(0, count - 1)) }
}
