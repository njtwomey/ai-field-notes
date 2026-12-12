import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  Toggle,
  useJob,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import palette from '@design/palette.json'
import { contentStage } from '@/workers/stage'
import {
  CLASSES,
  receptiveFieldSide,
  type SegModel,
  type SegRun,
  type SegSetup,
  SHOWN,
  SIDE,
  segmentationData,
} from '../_shared/pixel-segmentation'

const MODELS: { value: SegModel; label: string }[] = [
  { value: 'pixel', label: '1 × 1 convolutions only' },
  { value: 'dilated', label: 'dilated 3 × 3, full resolution' },
  { value: 'pooled', label: 'pool twice, upsample × 4' },
]

/** Seed of the data and the initialisation. */
const SEED = 0

/** The class colours: background muted, then one palette slot per shape. */
const classRamp = (t: Tokens) => [t.muted, t.tab0, t.tab1, t.tab2]

/** A SIDE × SIDE image as heatmap rows, row 0 of the image at the top. */
const rowsOf = (flat: ArrayLike<number>) =>
  Array.from({ length: SIDE }, (_, i) => Array.from({ length: SIDE }, (_, j) => flat[(SIDE - 1 - i) * SIDE + j]))
const AXIS = Array.from({ length: SIDE }, (_, i) => i)
const HW = SIDE * SIDE
/** The predicted map shown before the first run finishes: all background. */
const BLANK: number[] = new Array<number>(HW).fill(0)

/** One small square tile: a greyscale image or a label map in the class colours. */
function Tile({ values, labels, title }: { values: ArrayLike<number>; labels: boolean; title: string }) {
  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(rowsOf(values), {
            x: AXIS,
            y: AXIS,
            smooth: 'cells',
            ramp: labels ? classRamp(t) : palette.sequential,
            range: (labels ? [0, CLASSES.length - 1] : [0, 1]) as [number, number],
            colourBar: false,
          }),
        ],
        {
          figure: fig,
          title,
          aspect: 'equal',
          legend: false,
          tooltip: false,
          x: { limits: [-0.5, SIDE - 0.5], show: false, splitLine: false },
          y: { limits: [-0.5, SIDE - 0.5], show: false, splitLine: false },
        },
      ),
    [values, labels, title, t],
  )
  return <ResponsiveChart className="min-w-0" square label={title} build={build} />
}

/** The last value that was defined, kept on screen while a new one is computed. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * A small network trained in the page to label every pixel of shapes images, scrubbed through training: three test
 * images with their true and predicted labels, and the test pixel accuracy and mean IoU by step.
 */
export function PixelLabelling() {
  const t = useTokens()
  const { values, set } = useParams({
    model: 'dilated' as SegModel,
    weighted: false as boolean,
    steps: 150,
    learningRate: 0.02,
  })
  const { model, weighted, steps, learningRate } = values
  const setup: SegSetup = useMemo(
    () => ({ model, weighted, steps, learningRate, seed: SEED }),
    [model, weighted, steps, learningRate],
  )
  const data = useMemo(() => segmentationData(SEED), [])
  const field = useMemo(() => receptiveFieldSide(model), [model])

  const stages = useMemo(
    () => [
      contentStage<undefined, SegRun>({
        name: 'training the network',
        module: 'semantic-segmentation/segmentation',
        fn: 'train',
        input: () => setup,
      }),
    ],
    [setup],
  )
  const job = useJob<SegRun>({ stages, inputs: [stages] })
  const run = useLastResult<SegRun | null>(job.phase === 'done' ? job.result : undefined, null)
  const stale = job.phase === 'running'

  const count = run?.steps.length ?? 1
  const walk = usePlayback(count, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [setup, pause, seek])
  const at = Math.min(walk.frame, count - 1)
  const tiles = useMemo(
    () =>
      SHOWN.map((i) => ({
        image: data.testImages.subarray(i * HW, (i + 1) * HW),
        truth: data.yTest.subarray(i * HW, (i + 1) * HW),
      })),
    [data],
  )

  const buildCurves = useCallback(
    (fig: Figure) => {
      if (!run)
        return cartesian([], {
          figure: fig,
          x: { label: 'training step', limits: [0, steps] },
          y: { label: 'test score', limits: [0, 1] },
        })
      const step = run.steps[at]
      return cartesian(
        [
          lines([
            {
              name: 'pixel accuracy',
              x: run.steps,
              y: run.pixelAccuracy,
              colour: t.tab3,
              width: 2,
              opacity: stale ? 0.4 : 1,
            },
            { name: 'mean IoU', x: run.steps, y: run.meanIou, colour: t.tab4, width: 2, opacity: stale ? 0.4 : 1 },
            { name: 'current step', x: [step, step], y: [0, 1], colour: t.muted, width: 1 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'training step', limits: [0, Math.max(1, run.steps[run.steps.length - 1])] },
          y: { label: 'test score', limits: [0, 1] },
        },
      )
    },
    [run, at, stale, steps, t],
  )

  const iou = run?.classIou[at]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Labelling every pixel"
      caption="A small network trained in the page on 160 images of the engine's shapes data set (16 × 16 pixels, two shapes each, every shape equally bright) to label each pixel background (grey), circle, square or triangle, with per-pixel cross-entropy and Adam. Top: three test images. Middle: their true labels. Bottom: the network's labels at the step chosen with the player. Right: pixel accuracy and mean IoU over 40 test images. Labelling every pixel background already scores a pixel accuracy of 0.81 and a mean IoU of 0.20. The 1 × 1 network sees one pixel, so it can find the shapes but not tell them apart: its pixel accuracy reaches 0.90 while its mean IoU stays at 0.37, with no square or triangle pixel correct. The two networks with a receptive field of 15 or 18 pixels see whole shapes and start to separate them. Inverse-frequency class weights trade pixel accuracy for IoU on the shape classes."
      controls={
        <>
          <Select label="network" value={model} onChange={(v) => set({ model: v as SegModel })} options={MODELS} />
          <Toggle label="weight classes by inverse frequency" value={weighted} onChange={(v) => set({ weighted: v })} />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={20}
            max={2000}
            step={10}
            integer
            ladder={[50, 150, 500, 1000]}
          />
          <NumberField
            label="learning rate"
            value={learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={0.001}
            max={0.1}
            step={0.001}
            ladder={[0.005, 0.01, 0.02, 0.05]}
          />
          <div className="w-full">
            <Player controller={walk} stamp={(k) => `step ${run?.steps[k] ?? 0}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'receptive field', value: `${field} × ${field} pixels` },
        { label: 'step', value: run ? String(run.steps[at]) : '…' },
        { label: 'pixel accuracy', value: run ? formatNumber(run.pixelAccuracy[at]) : '…' },
        { label: 'mean IoU', value: run ? formatNumber(run.meanIou[at]) : '…' },
        ...CLASSES.map((c, k) => ({
          label: `IoU ${c}`,
          value: iou && Number.isFinite(iou[k]) ? formatNumber(iou[k]) : '…',
        })),
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <div className="grid grid-cols-3 gap-1">
          {tiles.map((tile, k) => (
            <Tile key={`image-${k}`} values={tile.image} labels={false} title={`test image ${k + 1}`} />
          ))}
          {tiles.map((tile, k) => (
            <Tile key={`truth-${k}`} values={tile.truth} labels title="true labels" />
          ))}
          {tiles.map((_, k) => (
            <Tile key={`predicted-${k}`} values={run ? run.predictions[at][k] : BLANK} labels title="predicted" />
          ))}
        </div>
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 280}
          label="Test pixel accuracy and mean IoU by training step"
          build={buildCurves}
        />
      </div>
    </FigureFrame>
  )
}
