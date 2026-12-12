import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Choice,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { GeometryCheckpoint, GeometryInput, GeometryLoss, GeometryResult } from '../_shared/embedding-geometry'

const NONE: GeometryCheckpoint[] = []

const OBJECTIVES: { value: GeometryLoss; label: string }[] = [
  { value: 'infonce', label: 'InfoNCE' },
  { value: 'vicreg', label: 'VICReg' },
  { value: 'variance', label: 'invariance + variance' },
  { value: 'invariance', label: 'invariance only' },
]

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * Label-free geometry of a linear encoder's embeddings during joint-embedding training, beside the accuracy of a linear
 * probe for the classes hidden in the data. Panels: effective rank (RankMe and centred), probe accuracy, the
 * alignment-uniformity plane and anisotropy, each against the training step.
 */
export function GeometryPanel() {
  const t = useTokens()
  const { values, set } = useParams({
    loss: 'infonce' as GeometryLoss,
    steps: 400,
    learningRate: 0.01,
    temperature: 0.2,
    seed: 1,
  })
  const stages = useMemo(() => {
    const input: GeometryInput = values
    return [
      contentStage<undefined, GeometryResult>({
        name: 'training the encoder',
        module: 'evaluating-representations/_shared/embedding-geometry',
        fn: 'geometry',
        input: () => input,
      }),
    ]
  }, [values])
  const job = useJob<GeometryResult>({ stages, inputs: [values] })
  const checkpoints = useLastResult(job.phase === 'done' ? job.result?.checkpoints : undefined, NONE)
  const stale = job.phase === 'running'
  const opacity = stale ? 0.4 : 1

  const playback = usePlayback(Math.max(1, checkpoints.length), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [checkpoints, pause, seek])
  const k = Math.min(playback.frame, Math.max(0, checkpoints.length - 1))
  const current = checkpoints[k]
  const steps = useMemo(() => checkpoints.map((c) => c.step), [checkpoints])
  const marker = useMemo(
    () => (current ? [referenceLines({ x: [current.step] }, { colour: t.muted, dash: 'dotted' })] : []),
    [current, t],
  )
  const xAxis = useMemo(
    () => ({ label: 'training step', limits: [0, values.steps] as [number, number] }),
    [values.steps],
  )

  const buildRank = useCallback(
    (fig: Figure) =>
      cartesian(
        current
          ? [
              ...marker,
              lines([
                {
                  name: 'RankMe (raw)',
                  x: steps,
                  y: checkpoints.map((c) => c.rankMe),
                  colour: t.tab0,
                  width: 2,
                  opacity,
                },
                {
                  name: 'centred',
                  x: steps,
                  y: checkpoints.map((c) => c.centredRank),
                  colour: t.tab1,
                  width: 2,
                  opacity,
                },
              ]),
              points([
                {
                  x: [current.step, current.step],
                  y: [current.rankMe, current.centredRank],
                  colour: t.fg,
                  symbol: 'diamond',
                  size: 9,
                },
              ]),
            ]
          : [],
        { figure: fig, x: xAxis, y: { label: 'effective rank', limits: [0, 8] } },
      ),
    [checkpoints, current, marker, opacity, steps, t, xAxis],
  )

  const buildProbe = useCallback(
    (fig: Figure) =>
      cartesian(
        current
          ? [
              ...marker,
              referenceLines({ y: [{ value: 0.25, label: 'chance' }] }, { colour: t.muted, dash: 'dashed' }),
              lines([
                {
                  name: 'probe accuracy',
                  x: steps,
                  y: checkpoints.map((c) => c.probe),
                  colour: t.tab2,
                  width: 2,
                  opacity,
                },
              ]),
              points([{ x: [current.step], y: [current.probe], colour: t.fg, symbol: 'diamond', size: 9 }]),
            ]
          : [],
        { figure: fig, x: xAxis, y: { label: 'held-out accuracy of a linear probe', limits: [0, 1] } },
      ),
    [checkpoints, current, marker, opacity, steps, t, xAxis],
  )

  const buildPlane = useCallback(
    (fig: Figure) =>
      cartesian(
        current
          ? [
              lines([
                {
                  name: 'trajectory',
                  x: checkpoints.map((c) => c.uniformity),
                  y: checkpoints.map((c) => c.alignment),
                  colour: t.tab0,
                  width: 1.5,
                  opacity,
                },
              ]),
              points([
                {
                  name: 'start',
                  x: [checkpoints[0].uniformity],
                  y: [checkpoints[0].alignment],
                  colour: t.muted,
                  size: 8,
                },
                {
                  name: `step ${current.step}`,
                  x: [current.uniformity],
                  y: [current.alignment],
                  colour: t.fg,
                  symbol: 'diamond',
                  size: 10,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'uniformity (lower is more uniform)', limits: [-4, 0.1] },
          y: { label: 'alignment (lower is better)', limits: [0, 1.5] },
        },
      ),
    [checkpoints, current, opacity, t],
  )

  const buildAnisotropy = useCallback(
    (fig: Figure) =>
      cartesian(
        current
          ? [
              ...marker,
              lines([
                {
                  name: 'anisotropy',
                  x: steps,
                  y: checkpoints.map((c) => c.anisotropy),
                  colour: t.tab3,
                  width: 2,
                  opacity,
                },
              ]),
              points([{ x: [current.step], y: [current.anisotropy], colour: t.fg, symbol: 'diamond', size: 9 }]),
            ]
          : [],
        { figure: fig, x: xAxis, y: { label: 'mean cosine similarity of pairs', limits: [-0.2, 1.05] } },
      ),
    [checkpoints, current, marker, opacity, steps, t, xAxis],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={playback}
      title="Label-free geometry of embeddings during training"
      caption={`Gaussian points in eight dimensions carry four classes, placed at the corners of a square on coordinates 4 and 5; each training view adds noise whose standard deviation grows from 0.2 on the first coordinate to 1.6 on the last. A linear encoder with a bias and eight outputs is trained with Adam on 512 points, and every 10 steps the figure measures the embeddings of all 512. Top left: the effective rank of the raw embeddings (RankMe) and of the centred ones. Top right: the held-out accuracy of a linear probe for the four classes, which the encoder never sees. Bottom left: alignment of two noisy views against uniformity on the sphere, from the start (grey) to the playback step. Bottom right: anisotropy, the mean cosine similarity of two different points. InfoNCE spreads the embeddings over about 6.6 directions with no common offset; VICReg keeps about 4.8 with a similar probe accuracy, so a higher rank does not mean a better probe. The variance hinge alone collapses to the least noisy input direction, which holds no class information, and the probe falls to chance. Invariance alone collapses every point onto one vector: RankMe falls to 1 and the anisotropy rises to 1, while the centred rank is 0. Press play to scrub through training.${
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
        { label: 'RankMe', value: current ? formatNumber(current.rankMe) : '—' },
        { label: 'centred effective rank', value: current ? formatNumber(current.centredRank) : '—' },
        { label: 'alignment', value: current ? formatNumber(current.alignment) : '—' },
        { label: 'uniformity', value: current ? formatNumber(current.uniformity) : '—' },
        { label: 'anisotropy', value: current ? formatNumber(current.anisotropy) : '—' },
        { label: 'probe accuracy', value: current ? formatNumber(current.probe) : '—' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.3} narrowAspect={1.4} build={buildRank} />
        <ResponsiveChart aspect={1.3} narrowAspect={1.4} build={buildProbe} />
        <ResponsiveChart aspect={1.3} narrowAspect={1.4} build={buildPlane} />
        <ResponsiveChart aspect={1.3} narrowAspect={1.4} build={buildAnisotropy} />
      </div>
    </FigureFrame>
  )
}
