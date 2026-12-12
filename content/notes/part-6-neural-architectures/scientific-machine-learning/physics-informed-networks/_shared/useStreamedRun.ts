import { useMemo, useState } from 'react'
import { useJob } from 'omai-render/react'
import { contentStage } from '@/workers/stage'
import type { PinnSnapshot } from './pinn'
import type { PinnRunInput } from './pinn-runs.stage'

/**
 * Trains one physics-informed network in the stage worker (`pinn-runs.stage.ts`) and returns every snapshot of the
 * finished run, so that a player can scrub the training. While a new run trains, the last finished run stays (marked
 * `stale`) and `progress` counts the share of steps taken. The run restarts when `input` changes identity, so pass a
 * memoised input.
 *
 * @param input The problem, its coefficient and the training options.
 * @returns The snapshots, whether a run is training, its progress, whether the snapshots belong to an older input, and
 *   the worker's error, if any.
 */
export function usePinnRun(input: PinnRunInput): {
  snapshots: PinnSnapshot[]
  running: boolean
  progress: number
  stale: boolean
  error?: string
} {
  const stages = useMemo(
    () => [
      contentStage<undefined, PinnSnapshot[]>({
        name: 'training',
        module: 'physics-informed-networks/_shared/pinn-runs',
        fn: 'pinnRun',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<PinnSnapshot[]>({ stages, inputs: [input] })
  const [last, setLast] = useState<{ input: PinnRunInput; snapshots: PinnSnapshot[] } | null>(null)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && (last === null || last.snapshots !== finished)) setLast({ input, snapshots: finished })
  const snapshots = finished ?? last?.snapshots ?? []
  return {
    snapshots,
    running: job.phase === 'running',
    progress: job.progress,
    stale: finished === undefined && last !== null && last.input !== input,
    ...(job.phase === 'error' ? { error: String(job.error) } : {}),
  }
}
