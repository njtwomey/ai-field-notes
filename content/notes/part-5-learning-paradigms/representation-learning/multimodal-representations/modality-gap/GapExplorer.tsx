import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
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
import { gapPlane, shiftByGap, shiftMetrics, type GapView } from '../_shared/gap-geometry'
import type { GapInput, GapResult } from '../_shared/modality-gap.stage'

const LINKED = 15
const percent = (v: number) => `${(100 * v).toFixed(1)}%`

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined, initial: R | undefined): R | undefined {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * A tiny CLIP on toy image–caption pairs: the image and caption embeddings seen along the gap between their means, the
 * gap and the tightness of each modality's cone during training, and what shifting the embeddings along the gap does
 * to zero-shot accuracy and to the mix of images and captions among an image's neighbours.
 */
export function GapExplorer() {
  const t = useTokens()
  const { values, set } = useParams({ temperature: 0.01, steps: 400, seed: 1, lambda: 0 })
  const { temperature, steps, seed, lambda } = values

  const input = useMemo<GapInput>(() => ({ temperature, steps, seed }), [temperature, steps, seed])
  const stages = useMemo(
    () => [
      contentStage<undefined, GapResult>({
        name: 'training the two towers',
        module: 'multimodal-representations/_shared/modality-gap',
        fn: 'modalityGap',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<GapResult>({ stages, inputs: [input] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined, undefined)
  const checkpoints = useMemo(() => result?.checkpoints ?? [], [result])
  const stale = job.phase === 'running'

  const playback = usePlayback(Math.max(1, checkpoints.length), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [checkpoints, pause, seek])
  const current = checkpoints[Math.min(playback.frame, Math.max(0, checkpoints.length - 1))]

  const view = useMemo<GapView | null>(
    () =>
      current && result
        ? {
            images: current.images,
            texts: current.texts,
            prototypes: current.prototypes,
            combination: result.combination,
            heldOut: result.heldOut,
          }
        : null,
    [current, result],
  )
  const here = useMemo(() => (view ? shiftMetrics(view, lambda) : null), [view, lambda])
  const plane = useMemo(() => {
    if (!view) return null
    const shifted = shiftByGap(view, lambda)
    const p = gapPlane(shifted.images, shifted.texts)
    return {
      ...p,
      linkX: p.image[0].slice(0, LINKED).flatMap((x, i) => [x, p.text[0][i], NaN]),
      linkY: p.image[1].slice(0, LINKED).flatMap((y, i) => [y, p.text[1][i], NaN]),
    }
  }, [view, lambda])

  const buildPlane = useCallback(
    (fig: Figure) =>
      cartesian(
        plane
          ? [
              lines([{ x: plane.linkX, y: plane.linkY, colour: t.muted, width: 1 }]),
              points([
                { name: 'images', x: plane.image[0], y: plane.image[1], colour: t.tab0, size: 6 },
                { name: 'captions', x: plane.text[0], y: plane.text[1], colour: t.tab1, size: 7, symbol: 'cross' },
              ]),
            ]
          : [],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'along the gap $\\Delta$', limits: [-1.1, 1.1] },
          y: { label: 'across the gap (main direction)', limits: [-1.1, 1.1] },
        },
      ),
    [plane, t],
  )

  const trainingSteps = useMemo(() => checkpoints.map((c) => c.step), [checkpoints])
  const buildTraining = useCallback(
    (fig: Figure) =>
      cartesian(
        current
          ? [
              referenceLines({ x: [current.step] }, { colour: t.muted, dash: 'dotted' }),
              lines([
                {
                  name: 'gap $\\|\\Delta\\|$',
                  x: trainingSteps,
                  y: checkpoints.map((c) => c.gap),
                  colour: t.tab2,
                  width: 2,
                },
                {
                  name: 'image cone',
                  x: trainingSteps,
                  y: checkpoints.map((c) => c.imageCone),
                  colour: t.tab0,
                  width: 2,
                },
                {
                  name: 'caption cone',
                  x: trainingSteps,
                  y: checkpoints.map((c) => c.textCone),
                  colour: t.tab1,
                  width: 2,
                },
                {
                  name: 'image–own caption',
                  x: trainingSteps,
                  y: checkpoints.map((c) => c.matched),
                  colour: t.fg,
                  width: 1.5,
                  dash: 'dashed',
                },
              ]),
              points([
                {
                  x: [current.step, current.step, current.step, current.step],
                  y: [current.gap, current.imageCone, current.textCone, current.matched],
                  colour: t.fg,
                  symbol: 'diamond',
                  size: 8,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'training step', limits: [0, steps] },
          y: { label: 'distance or mean cosine', limits: [-0.2, 1.4] },
        },
      ),
    [checkpoints, current, trainingSteps, steps, t],
  )

  const buildShift = useCallback(
    (fig: Figure) => {
      const curve = current?.curve ?? []
      const x = curve.map((c) => c.lambda)
      return cartesian(
        curve.length
          ? [
              lines([
                { name: 'zero-shot accuracy', x, y: curve.map((c) => c.zeroShot), colour: t.tab3, width: 2 },
                {
                  name: 'captions among an image’s 10 nearest',
                  x,
                  y: curve.map((c) => c.captionShare),
                  colour: t.tab4,
                  width: 2,
                },
                {
                  name: 'image–own caption cosine',
                  x,
                  y: curve.map((c) => c.matched),
                  colour: t.fg,
                  width: 1.5,
                  dash: 'dashed',
                },
              ]),
              ...(here
                ? [
                    points([
                      {
                        x: [lambda, lambda, lambda],
                        y: [here.zeroShot, here.captionShare, here.matched],
                        colour: t.fg,
                        symbol: 'diamond',
                        size: 8,
                      },
                    ]),
                  ]
                : []),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'shift $\\lambda$ (1 closes the gap, −1 doubles it)', limits: [-1, 1] },
          y: { label: 'share or cosine', limits: [-0.2, 1] },
        },
      )
    },
    [current, here, lambda, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={playback}
      title="The modality gap in a tiny CLIP"
      caption={`Two small networks map toy images (a shape, a size and a colour drawn at a random place and angle) and noisy captions of them into a shared 16-dimensional space, trained with CLIP's loss at a fixed temperature $\\tau$ on 300 pairs. Each frame is a checkpoint of training on 120 test pairs. Left: images (dots) and captions (crosses) seen along the gap $\\Delta$ between their means and along the main direction across it; grey lines join 15 images to their captions. Top right: the gap $\\|\\Delta\\|$, the mean cosine of two images and of two captions (each modality's cone) and the mean cosine of an image and its own caption. Bottom right: shifting every image by $-(\\lambda/2)\\Delta$ and every caption by $+(\\lambda/2)\\Delta$, then rescaling to unit length, against zero-shot accuracy, the share of captions among each image's 10 nearest neighbours and the image–caption cosine. Drag the vertical line to set $\\lambda$. At step 0 the two random networks put their outputs in two separate narrow cones. At $\\tau = 0.01$, the value CLIP learns, training shrinks the gap slowly and leaves it at about half its first size after 400 steps; at $\\tau = 1$ it closes within a few dozen steps. Closing the gap barely changes zero-shot accuracy, which ranks captions for one image, but it raises every image–caption cosine and lets captions enter an image's neighbourhood. Press play to scrub through training.${
        stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''
      }${job.phase === 'error' ? ` (The run failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <NumberField
            label="temperature $\tau$"
            value={temperature}
            onChange={(v) => set({ temperature: v })}
            min={0.005}
            max={2}
            log
            ladder={[0.01, 0.03, 0.1, 0.3, 1]}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={20}
            max={1200}
            integer
            ladder={[100, 200, 400, 800]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
          <NumberField
            label="shift $\lambda$"
            value={lambda}
            onChange={(v) => set({ lambda: v })}
            min={-1}
            max={1}
            step={0.05}
          />
          <div className="w-full">
            <Player controller={playback} stamp={(frame) => `step ${checkpoints[frame]?.step ?? 0} of ${steps}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'step', value: current ? current.step : '—' },
        { label: 'gap $\\|\\Delta\\|$ after the shift', value: here ? formatNumber(here.gap) : '—' },
        { label: 'image cone', value: current ? formatNumber(current.imageCone) : '—' },
        { label: 'caption cone', value: current ? formatNumber(current.textCone) : '—' },
        { label: 'image–own caption cosine', value: here ? formatNumber(here.matched) : '—' },
        { label: 'zero-shot accuracy', value: here ? percent(here.zeroShot) : '—' },
        { label: 'captions among 10 nearest', value: here ? percent(here.captionShare) : '—' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildPlane} />
        <div className="flex min-w-0 flex-col gap-4">
          <ResponsiveChart aspect={1.6} narrowAspect={1.4} build={buildTraining} />
          <ResponsiveChart
            aspect={1.6}
            narrowAspect={1.4}
            build={buildShift}
            overlay={
              <DraggableLine
                colour={t.tab5}
                axis="x"
                value={lambda}
                onChange={(v) => set({ lambda: Math.round(v * 20) / 20 })}
                min={-1}
                max={1}
                step={0.05}
                label="shift λ"
              />
            }
          />
        </div>
      </div>
    </FigureFrame>
  )
}
