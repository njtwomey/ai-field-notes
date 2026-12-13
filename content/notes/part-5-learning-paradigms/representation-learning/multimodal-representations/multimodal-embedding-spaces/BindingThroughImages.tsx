import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, heatmap, lines, points, referenceLines } from 'omai-render/charts'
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
import palette from '@design/palette.json'
import { contentStage } from '@/workers/stage'
import type { BindingCheckpoint, BindingInput, BindingResult } from '../_shared/binding.stage'

type ImageTower = 'frozen' | 'trained'

const NONE: BindingCheckpoint[] = []
// The paired-shapes world has 24 kinds of object: 4 shapes, 2 sizes and 3 colours.
const CLASSES = 24
const CHANCE = 1 / CLASSES
const TOWER: { value: ImageTower; label: string }[] = [
  { value: 'frozen', label: 'frozen' },
  { value: 'trained', label: 'trained' },
]
const percent = (v: number) => `${(100 * v).toFixed(1)}%`

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * A sound tower bound to a tiny image–caption CLIP through images alone: retrieval between the three modalities during
 * the sound tower's training, and the similarity of each class's sounds to each class's caption, a pairing never seen
 * in training.
 */
export function BindingThroughImages() {
  const t = useTokens()
  const { values, set } = useParams({ anchorSteps: 200, soundSteps: 300, tower: 'frozen' as ImageTower, seed: 1 })
  const { anchorSteps, soundSteps, tower, seed } = values

  const input = useMemo<BindingInput>(
    () => ({ anchorSteps, soundSteps, freezeImages: tower === 'frozen', seed }),
    [anchorSteps, soundSteps, tower, seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, BindingResult>({
        name: 'training the image, caption and sound towers',
        module: 'multimodal-representations/_shared/binding',
        fn: 'binding',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<BindingResult>({ stages, inputs: [input] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined, undefined)
  const checkpoints = result?.checkpoints ?? NONE
  const stale = job.phase === 'running'

  const playback = usePlayback(Math.max(1, checkpoints.length), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [checkpoints, pause, seek])
  const current = checkpoints[Math.min(playback.frame, Math.max(0, checkpoints.length - 1))]

  const classes = useMemo(() => Array.from({ length: CLASSES }, (_, k) => k + 1), [])
  const ramp = useMemo(
    () => [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
    [t.mode],
  )
  const buildMatrix = useCallback(
    (fig: Figure) =>
      cartesian(
        current
          ? [
              heatmap(current.classSimilarity, {
                x: classes,
                y: classes,
                smooth: 'cells',
                ramp,
                centre: 0,
                range: [-1, 1],
                label: 'cosine similarity',
                cellText: (v, row, col) => `sounds of class ${row + 1}, caption of class ${col + 1}: ${v.toFixed(2)}`,
              }),
            ]
          : [],
        {
          figure: fig,
          title: 'Sounds against captions (never paired in training)',
          x: { label: 'caption of class', limits: [0.5, CLASSES + 0.5] },
          y: { label: 'sounds of class', limits: [0.5, CLASSES + 0.5] },
          legend: false,
        },
      ),
    [current, classes, ramp],
  )

  const steps = useMemo(() => checkpoints.map((c) => c.step), [checkpoints])
  const buildRetrieval = useCallback(
    (fig: Figure) =>
      cartesian(
        current
          ? [
              referenceLines(
                { x: [current.step], y: [{ value: CHANCE, label: 'chance' }] },
                { colour: t.muted, dash: 'dotted' },
              ),
              lines([
                {
                  name: 'image → caption (phase 1 pairs)',
                  x: steps,
                  y: checkpoints.map((c) => c.imageToCaption),
                  colour: t.fg,
                  width: 1.5,
                  dash: 'dashed',
                },
                {
                  name: 'sound → image (trained)',
                  x: steps,
                  y: checkpoints.map((c) => c.soundToImage),
                  colour: t.tab0,
                  width: 2,
                },
                {
                  name: 'sound → caption (emergent)',
                  x: steps,
                  y: checkpoints.map((c) => c.soundToCaption),
                  colour: t.tab1,
                  width: 2,
                },
                {
                  name: 'sound → class name (emergent zero-shot)',
                  x: steps,
                  y: checkpoints.map((c) => c.zeroShot),
                  colour: t.tab2,
                  width: 2,
                },
              ]),
              points([
                {
                  x: [current.step, current.step, current.step, current.step],
                  y: [current.imageToCaption, current.soundToImage, current.soundToCaption, current.zeroShot],
                  colour: t.fg,
                  symbol: 'diamond',
                  size: 8,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'sound-tower training step', limits: [0, soundSteps] },
          y: { label: 'top-1 retrieval accuracy', limits: [0, 1] },
        },
      ),
    [checkpoints, current, steps, soundSteps, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={playback}
      title="Binding sounds to captions through images"
      caption={`Toy objects (a shape, a size and a colour; 24 kinds) come as images, captions and sounds. Phase 1 trains an image tower and a caption tower with CLIP's loss on 300 image–caption pairs, for the given number of steps. Phase 2 trains a sound tower with the same loss on 300 image–sound pairs of other objects; the image tower is frozen, as in ImageBind, or keeps training. No sound is ever paired with a caption. Each frame is a checkpoint of phase 2, scored on 120 test objects. Left: cosine similarity of each kind's mean sound embedding with each kind's caption; a bright diagonal means sounds have landed next to the captions that describe them. Right: top-1 retrieval, which counts a hit when the nearest item shows the same kind of object; the dotted line is chance, 1 in 24. With a trained image–caption space and a frozen image tower, sound-to-caption retrieval and zero-shot classification of sounds by class name rise with sound-to-image retrieval, though neither was trained. With 0 phase-1 steps the captions are random and nothing emerges; letting the image tower train in phase 2 moves the images away from their captions and the emergent alignment decays. Press play to scrub through phase 2.${
        stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''
      }${job.phase === 'error' ? ` (The run failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <NumberField
            label="phase 1 steps (image–caption)"
            value={anchorSteps}
            onChange={(v) => set({ anchorSteps: v })}
            min={0}
            max={1200}
            integer
            ladder={[0, 50, 100, 200, 400]}
          />
          <NumberField
            label="phase 2 steps (image–sound)"
            value={soundSteps}
            onChange={(v) => set({ soundSteps: v })}
            min={20}
            max={1200}
            integer
            ladder={[100, 200, 300, 600]}
          />
          <Choice
            label="image tower in phase 2"
            value={tower}
            options={TOWER}
            onChange={(v) => set({ tower: v })}
            width="auto"
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
          <div className="w-full">
            <Player controller={playback} stamp={(frame) => `step ${checkpoints[frame]?.step ?? 0} of ${soundSteps}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'image → caption after phase 1', value: result ? percent(result.anchorImageToCaption) : '—' },
        { label: 'sound → image', value: current ? percent(current.soundToImage) : '—' },
        { label: 'sound → caption', value: current ? percent(current.soundToCaption) : '—' },
        { label: 'sound → class name', value: current ? percent(current.zeroShot) : '—' },
        { label: 'chance', value: percent(CHANCE) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildMatrix} />
        <ResponsiveChart className="min-w-0" square build={buildRetrieval} />
      </div>
    </FigureFrame>
  )
}
