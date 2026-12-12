/**
 * View pieces shared by the SVFM pages, beside shared.tsx: series colours, layer filtering, the time player, the
 * training row, the posterior chart's layers and the workers of a run and of the NFE study.
 */
import { useEffect } from 'react'
import { lines, type Layer } from 'omai-render/charts'
import { ControlPanel, NumberField, usePlayback, useTokens } from 'omai-render/react'

export type Tokens = ReturnType<typeof useTokens>

/** The k-th categorical colour (fixed per component, class or target). */
export const tab = (t: Tokens, k: number) =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k % 8] ?? t.fg

/** The layers that are present (an empty layer is left out). */
export const present = (layers: readonly (Layer | null | false | undefined)[]): Layer[] =>
  layers.filter((l): l is Layer => Boolean(l))

/** A player over a run's frames, opening at t = 0 for each run. */
export function useTimePlayer(run: unknown, frames: number) {
  const playback = usePlayback(Math.max(1, frames), { fps: 10 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  return { playback, frame: Math.min(playback.frame, Math.max(0, frames - 1)) }
}

/** The training row: iterations, the Adam rate and the seed. */
export const TRAIN_DEFAULTS = { steps: 300, learningRate: 0.01, seed: 0 }
export type TrainValues = typeof TRAIN_DEFAULTS
export function TrainingControls({
  values,
  onChange,
  title = 'training',
  stepsLabel = 'iterations',
}: {
  values: TrainValues
  onChange: (patch: Partial<TrainValues>) => void
  title?: string
  stepsLabel?: string
}) {
  return (
    <ControlPanel title={title} columns={3}>
      <NumberField
        label={stepsLabel}
        value={values.steps}
        onChange={(steps) => onChange({ steps })}
        min={1}
        max={5000}
        step={1}
        integer
        ladder={[150, 300, 500, 1000]}
      />
      <NumberField
        label="Adam rate"
        value={values.learningRate}
        onChange={(learningRate) => onChange({ learningRate })}
        min={1e-4}
        max={0.1}
        log
        ladder={[0.003, 0.01]}
      />
      <NumberField
        label="seed"
        value={values.seed}
        onChange={(seed) => onChange({ seed })}
        min={0}
        max={9999}
        step={1}
        integer
      />
    </ControlPanel>
  )
}

/** π(t) of each component along one path (weights [(T + 1) × P × K]), with the time shown as a dashed line. */
export function posteriorLayers(
  t: Tokens,
  gridTimes: ArrayLike<number>,
  weights: ArrayLike<number>,
  P: number,
  K: number,
  pin: number,
  now: number,
): Layer[] {
  const x = Array.from(gridTimes)
  const curves =
    K > 1
      ? lines(
          Array.from({ length: K }, (_, k) => ({
            name: 'component ' + (k + 1),
            x,
            y: x.map((_, i) => weights[(i * P + pin) * K + k]),
            colour: tab(t, k),
            markers: true,
          })),
        )
      : null
  return present([
    curves,
    lines([{ name: 'time t', x: [now, now], y: [0, 1], colour: t.muted, dash: 'dashed', width: 1 }]),
  ])
}

/** The worker of a run (svfm-run.ts svfmJob) and of the NFE study (nfeJob). */
export const createSvfmWorker = () => new Worker(new URL('./svfm.worker.ts', import.meta.url), { type: 'module' })
export const createNfeWorker = () => new Worker(new URL('./nfe.worker.ts', import.meta.url), { type: 'module' })
