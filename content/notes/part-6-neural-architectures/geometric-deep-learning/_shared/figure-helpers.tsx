/**
 * Figure plumbing shared by the geometric-deep-learning notes: a training run sliced between frames, and an axis range
 * that only grows until its key changes. The sliced run is copied from
 * graph-neural-networks/graph-learning-tasks/_shared/figure-helpers.tsx (a note may not import across sub-chapters);
 * the two copies should merge into site/src/components/widgets/.
 */
import { useEffect, useState } from 'react'
import { unionRange } from 'omai-render/figure'

/** An axis range. */
export type Range = [number, number]

/**
 * An axis range that only grows, so an axis does not jump while a run fills in, and starts again from `fit` when
 * `key` changes.
 */
export function useHeldRange(fit: Range, key: string): Range {
  const [held, setHeld] = useState({ key, range: fit })
  const next: Range = held.key === key ? ((unionRange([held.range, fit]) as Range | undefined) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

/** Milliseconds of work per slice, so the page stays responsive while a run fills in. */
const SLICE = 25
/** Checkpoints per slice at most, so a slice ends even where the clock does not advance during a task. */
const MAX_PER_SLICE = 50

/**
 * Runs a generator of checkpoints in short slices between frames and returns the checkpoints so far, keyed to the
 * setup that started it: a new setup restarts the run. A generator that throws ends the run with its error.
 */
export function useSlicedRun<S, C>(setup: S, run: (setup: S) => Generator<C>) {
  const [state, setState] = useState<{ setup: S; checkpoints: C[]; done: boolean; error: string | null }>({
    setup,
    checkpoints: [],
    done: false,
    error: null,
  })
  useEffect(() => {
    const it = run(setup)
    const checkpoints: C[] = []
    let timer = 0
    const slice = () => {
      const start = performance.now()
      let done = false
      let error: string | null = null
      try {
        for (let k = 0; k < MAX_PER_SLICE && performance.now() - start < SLICE; k++) {
          const next = it.next()
          if (next.done) {
            done = true
            break
          }
          checkpoints.push(next.value)
        }
      } catch (e) {
        console.error(e)
        error = e instanceof Error ? e.message : String(e)
        done = true
      }
      setState({ setup, checkpoints: [...checkpoints], done, error })
      if (!done) timer = window.setTimeout(slice, 0)
    }
    timer = window.setTimeout(slice, 0)
    return () => window.clearTimeout(timer)
  }, [setup, run])
  return state.setup === setup ? state : { setup, checkpoints: [] as C[], done: false, error: null }
}
