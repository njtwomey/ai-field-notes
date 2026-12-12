import { useEffect, useMemo, useState, type ReactNode } from 'react'
import { Readouts, useJob, usePlayback, type ReadoutItem } from 'omai-render/react'
import { contentStage } from '@/workers/stage'
import type { AutoencoderRun } from './autoencoder-run'
import type { TrainInput } from './autoencoder-run.stage'

/** Readouts in titled groups, drawn under a figure's charts. */
export function ReadoutGroups({ groups }: { groups: readonly { title: ReactNode; items: readonly ReadoutItem[] }[] }) {
  return (
    <div className="flex flex-wrap gap-x-8 gap-y-3">
      {groups.map((g, i) => (
        <div key={i} className="flex min-w-0 flex-col gap-1">
          <div className="text-xs text-muted-foreground">{g.title}</div>
          <Readouts items={g.items} />
        </div>
      ))}
    </div>
  )
}

/** The last defined value (a finished job's result), kept while a new one is computed. */
export function useLastResult<T>(value: T | undefined): T | undefined {
  const [last, setLast] = useState<T | undefined>(value)
  if (value !== undefined && value !== last) setLast(value)
  return value ?? last
}

/** A finished run with the input it was trained from, so a figure draws what the run was made with. */
export interface TrainedRun {
  readonly input: TrainInput
  readonly run: AutoencoderRun
}

/**
 * Train an autoencoder in the stage worker (`autoencoder-run.stage.ts`) whenever its input changes, keeping the last
 * finished run while a new one trains. `input` must be memoised.
 */
export function useAutoencoderRun(input: TrainInput) {
  const stages = useMemo(
    () => [
      contentStage<undefined, AutoencoderRun>({
        name: 'training',
        module: 'autoencoders/_shared/autoencoder-run',
        fn: 'train',
        input: () => input,
      }),
      { name: 'done', weight: 0, run: (run: AutoencoderRun): TrainedRun => ({ input, run }) },
    ],
    [input],
  )
  const job = useJob<TrainedRun>({ stages, inputs: [input] })
  const trained = useLastResult(job.phase === 'done' ? job.result : undefined)
  const running = job.phase === 'running'
  return {
    trained,
    /** Whether the drawn run is not the one the controls ask for (still training, or failed). */
    stale: trained?.input !== input,
    running,
    status: running
      ? `training… ${Math.round(100 * job.progress)}%`
      : job.phase === 'error'
        ? `training failed: ${String(job.error)}`
        : '',
  }
}

/** A walk-through over a run's checkpoints that starts again at the first one for every new run. */
export function useCheckpointPlayer(run: AutoencoderRun | undefined, start = 0) {
  const count = Math.max(1, run?.checkpoints.length ?? 0)
  const playback = usePlayback(count, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(Math.min(start, count - 1))
  }, [run, start, count, pause, seek])
  const at = Math.min(playback.frame, count - 1)
  return { playback, at, checkpoint: run?.checkpoints[at] }
}
