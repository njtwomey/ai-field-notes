import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  usePlayback,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { CollapseCheckpoint, CollapseInput, CollapseLoss, CollapseResult } from '../_shared/collapse'

/** Singular values below this are drawn on the floor of the log axis. */
const FLOOR = 1e-4
const INDEX = Array.from({ length: 8 }, (_, i) => i + 1)
const NONE: CollapseCheckpoint[] = []

const OBJECTIVES: { value: CollapseLoss; label: string }[] = [
  { value: 'invariance', label: 'invariance only' },
  { value: 'variance', label: 'invariance + variance' },
  { value: 'vicreg', label: 'VICReg' },
  { value: 'infonce', label: 'InfoNCE' },
]

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * The spectrum of a linear encoder's embeddings during training on one of four joint-embedding objectives, with
 * augmentation noise that grows across the input coordinates. Left: singular values at the playback step (log scale)
 * against step 0. Right: effective rank over training.
 */
export function CollapseSpectrum() {
  const t = useTokens()
  const { values, set } = useParams({
    loss: 'infonce' as CollapseLoss,
    steps: 400,
    learningRate: 0.01,
    temperature: 0.5,
    seed: 1,
  })

  const stages = useMemo(() => {
    const input: CollapseInput = values
    return [
      contentStage<undefined, CollapseResult>({
        name: 'training the encoder',
        module: 'theory-of-representation-learning/_shared/collapse',
        fn: 'collapse',
        input: () => input,
      }),
    ]
  }, [values])
  const job = useJob<CollapseResult>({ stages, inputs: [values] })
  const checkpoints = useLastResult(job.phase === 'done' ? job.result?.checkpoints : undefined, NONE)
  const stale = job.phase === 'running'

  const playback = usePlayback(Math.max(1, checkpoints.length), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [checkpoints, pause, seek])
  const k = Math.min(playback.frame, Math.max(0, checkpoints.length - 1))
  const current = checkpoints[k]
  const first = checkpoints[0]
  const floored = (s: readonly number[]) => s.map((v) => Math.max(FLOOR, v))

  const buildSpectrum = useCallback(
    (fig: Figure) =>
      cartesian(
        current && first
          ? [
              lines([
                {
                  name: 'step 0',
                  x: INDEX,
                  y: floored(first.singular),
                  colour: t.muted,
                  dash: 'dashed',
                },
                {
                  name: `step ${current.step}`,
                  x: INDEX,
                  y: floored(current.singular),
                  colour: t.tab0,
                  width: 2.5,
                  opacity: stale ? 0.4 : 1,
                },
              ]),
              points([
                {
                  x: INDEX,
                  y: floored(current.singular),
                  colour: t.tab0,
                  size: 7,
                  opacity: stale ? 0.4 : 1,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'singular value index (largest first)', limits: [0.5, 8.5] },
          y: { label: 'standard deviation along the axis', scale: 'log', limits: [FLOOR, 10] },
        },
      ),
    [current, first, stale, t],
  )

  const buildRank = useCallback(
    (fig: Figure) =>
      cartesian(
        current
          ? [
              referenceLines({ x: [current.step] }, { colour: t.muted, dash: 'dotted' }),
              lines([
                {
                  name: 'effective rank',
                  x: checkpoints.map((c) => c.step),
                  y: checkpoints.map((c) => c.effectiveRank),
                  colour: t.tab1,
                  width: 2,
                  opacity: stale ? 0.4 : 1,
                },
              ]),
              points([{ x: [current.step], y: [current.effectiveRank], colour: t.fg, symbol: 'diamond', size: 10 }]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'training step', limits: [0, values.steps] },
          y: { label: 'effective rank', limits: [0, 8] },
        },
      ),
    [checkpoints, current, stale, t, values.steps],
  )

  const largest = current ? current.singular[0] : 0
  const alive = current ? current.singular.filter((s) => s > 0.01 * Math.max(largest, 1e-12)).length : 0

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={playback}
      title="Dimensional collapse in a linear encoder"
      caption={`Standard Gaussian data in eight dimensions; each view adds noise whose standard deviation grows from 0.2 on the first input coordinate to 1.6 on the last, so it exceeds the data's spread on the last three. A linear encoder with eight outputs is trained with Adam on 512 points. Left: the singular values of the centred clean embeddings divided by $\\sqrt{n}$, which are the standard deviations along the principal axes, at the playback step (solid) and at step 0 (dashed); values below $10^{-4}$ sit on the floor. Right: their effective rank, which is 0 once the total variance falls below a millionth of its starting value. Invariance alone collapses completely. Adding the variance hinge gives dimensional collapse: every output picks the least noisy input direction. VICReg's covariance term forces several directions and keeps about three. InfoNCE keeps every direction where the data vary more than the noise; at temperature 0.5 it drops the two noisiest, and at 0.2 it keeps all eight within 400 steps. Press play to scrub through training.${
        stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''
      }${job.phase === 'error' ? ` (The run failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <Choice
            label="objective"
            value={values.loss}
            options={OBJECTIVES}
            onChange={(v) => set({ loss: v })}
            width="auto"
          />
          <NumberField
            label="training steps"
            value={values.steps}
            onChange={(v) => set({ steps: v })}
            min={50}
            max={1600}
            integer
            ladder={[100, 200, 400, 800, 1600]}
          />
          <NumberField
            label="learning rate"
            value={values.learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={0.0005}
            max={0.1}
            log
            ladder={[0.003, 0.01, 0.03]}
          />
          <NumberField
            label="InfoNCE temperature"
            value={values.temperature}
            onChange={(v) => set({ temperature: v })}
            min={0.05}
            max={2}
            ladder={[0.1, 0.2, 0.5, 1]}
            disabled={values.loss !== 'infonce'}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
          <div className="w-full">
            <Player controller={playback} stamp={() => `step ${current ? current.step : 0} of ${values.steps}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'step', value: current ? current.step : '—' },
        { label: 'effective rank', value: current ? formatNumber(current.effectiveRank) : '—' },
        { label: 'largest singular value', value: current ? formatNumber(largest) : '—' },
        { label: 'axes above 1% of the largest', value: current ? alive : '—' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.2} narrowAspect={1.3} build={buildSpectrum} />
        <ResponsiveChart aspect={1.2} narrowAspect={1.3} build={buildRank} />
      </div>
    </FigureFrame>
  )
}
