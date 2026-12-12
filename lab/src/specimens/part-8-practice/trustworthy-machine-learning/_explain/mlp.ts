/**
 * Shared by the explanation pages: a small MLP trained on demand in the page's worker (`mlp.worker.ts` running
 * `trainMlp` from `network.ts`, omai-engine's nn, losses and optim), its checkpoints with a playback controller, and
 * number and image formatting. A run starts when the page passes a setup (its Train button) and stops when `stop` is
 * called; the last finished run stays on show.
 */
import { useEffect, useMemo, useState } from 'react'
import { workerStage } from 'omai-render/producer'
import { useJob, usePlayback } from 'omai-render/react'
import type { Mlp, MlpRun, MlpSetup } from './network'

const createWorker = () => new Worker(new URL('./mlp.worker.ts', import.meta.url), { type: 'module' })

/**
 * The training run of a setup (null until Train is pressed) and the network at the chosen checkpoint. `playback`
 * steps through the checkpoints (from the untrained network); it moves to the last one when a run finishes, and with
 * `latest` the network is always the last one.
 */
export function useTrainedMlp(setup: MlpSetup | null, options: { latest?: boolean } = {}) {
  const [stopped, setStopped] = useState<MlpSetup | null>(null)
  const active = setup !== null && stopped !== setup
  const job = useJob<MlpRun>({
    inputs: [setup],
    active,
    stages: [workerStage<undefined, MlpRun>({ name: 'train', createWorker, input: () => setup as MlpSetup })],
  })
  const [shown, setShown] = useState<{ setup: MlpSetup; run: MlpRun } | null>(null)
  if (setup !== null && job.result !== undefined && shown?.run !== job.result) setShown({ setup, run: job.result })
  const checkpoints = useMemo(() => shown?.run.checkpoints ?? [], [shown])
  const playback = usePlayback(Math.max(1, checkpoints.length), { fps: 10 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(Math.max(0, checkpoints.length - 1))
  }, [checkpoints, pause, seek])
  const last = Math.max(0, checkpoints.length - 1)
  const cpIndex = options.latest ? last : Math.min(playback.frame, last)
  const net: Mlp | null = checkpoints[cpIndex]?.net ?? null
  return {
    run: {
      running: job.phase === 'running',
      /** Stop was pressed before the run finished. */
      stopped: setup !== null && stopped === setup,
      error: job.error === undefined ? null : String(job.error),
      stop: () => setStopped(setup),
    },
    /** The setup of the run on show. */
    shownSetup: shown?.setup ?? null,
    checkpoints,
    cpIndex,
    playback,
    net,
    accuracy: shown?.run.accuracy ?? Number.NaN,
    /** The share of the current run done (1 when finished). */
    done: job.phase === 'done' ? 1 : job.progress,
  }
}

export type TrainedMlp = ReturnType<typeof useTrainedMlp>

/** Format a number to a few significant digits (— when not finite). */
export const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? String(Number(v.toPrecision(digits))) : '—')

/** Rows of an image [h, w] from a flat row-major vector, top row last (so row 0 is drawn at the top of a heatmap). */
export const imageRows = (v: ArrayLike<number>, h: number, w: number, offset = 0) =>
  Array.from({ length: h }, (_, r) => Array.from({ length: w }, (_, c) => v[offset + (h - 1 - r) * w + c]))
