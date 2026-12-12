/**
 * Pieces shared by the two mixture density figures: the run in the page's worker, the optimiser setting, the
 * checkpoint picked by the player (a new run opens at step 0) and the networks rebuilt for a run. The training-curve
 * plots are in `curves.tsx`.
 */
import { useEffect, useMemo } from 'react'
import { usePlayback } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { networks, type MdnMethod, type MdnNetworks, type MdnRun } from './mdn-run'

/** Slots: the squared-error network is slot 0 everywhere, the MDN slot 1 (its second mode slot 2). */
export const SLOT = { mean: 0, mdn: 1, second: 2 } as const

/** The run's worker. */
export const createWorker = () => new Worker(new URL('./mdn.worker.ts', import.meta.url), { type: 'module' })

/** The two full-batch optimisers. */
export type Optimiser = 'adam' | 'lbfgs'
export const OPTIMISERS: readonly { value: Optimiser; label: string }[] = [
  { value: 'adam', label: 'Adam' },
  { value: 'lbfgs', label: 'L-BFGS' },
]

/** The method of the optimiser setting: Adam with its step size, or L-BFGS with its memory. */
export const methodOf = (optimiser: Optimiser, stepSize: number, memory: number): MdnMethod =>
  optimiser === 'adam' ? { method: 'adam', stepSize } : { method: 'lbfgs', memory }

/** A number to three significant figures, or a dash. */
export const f3 = (v: number | undefined) =>
  v !== undefined && Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—'

/** Both networks of a run, rebuilt for its shapes. */
export function useNetworks(run: MdnRun | null): MdnNetworks | null {
  const key = run
    ? JSON.stringify([
        run.shift.length,
        run.input.data.problem === 'arm' ? 2 : 1,
        run.input.components,
        run.input.hidden,
      ])
    : ''
  return useMemo(() => {
    if (!key) return null
    const [d, D, K, hidden] = JSON.parse(key) as [number, number, number, number[]]
    return networks(d, D, K, hidden)
  }, [key])
}

/** The checkpoint shown: played, or picked by dragging the step marker; a new run opens at step 0. */
export function useCheckpoint(run: MdnRun | null) {
  const shots = run?.checkpoints ?? []
  const playback = usePlayback(Math.max(1, shots.length), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const index = Math.min(playback.frame, Math.max(0, shots.length - 1))
  const pickStep = (step: number) => {
    let best = 0
    shots.forEach((c, i) => {
      if (Math.abs(c.step - step) < Math.abs((shots[best]?.step ?? 0) - step)) best = i
    })
    pause()
    seek(best)
  }
  const stamp = (i: number) => `checkpoint: step ${shots[Math.min(i, shots.length - 1)]?.step ?? 0}`
  return { shots, index, shot: shots[index], playback, pickStep, stamp }
}
