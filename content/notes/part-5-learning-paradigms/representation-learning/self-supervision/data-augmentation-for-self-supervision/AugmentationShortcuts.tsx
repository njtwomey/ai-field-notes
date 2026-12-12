import { useCallback, useMemo, useState } from 'react'
import { cartesian, image, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import {
  type AugmentationInput,
  type AugmentationResult,
  EXAMPLES,
  SOURCE_SIZE,
  STRENGTHS,
} from '../_shared/augmentation-study'

const GAP = 1.12
const nearest = (v: number) =>
  STRENGTHS.reduce((best, s, i) => (Math.abs(s - v) < Math.abs((STRENGTHS[best] ?? 0) - v) ? i : best), 0)

/** The last finished result, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * Two encoders that learn nothing solve instance discrimination when the augmentations leave a shortcut: raw pixels
 * match uncropped views, and colour histograms match views whose colours were not distorted.
 */
export function AugmentationShortcuts() {
  const t = useTokens()
  const { values, set } = useParams({
    crop: 0.5,
    flip: true as boolean,
    greyscale: false as boolean,
    batch: 64,
    seed: 1,
    strength: 0,
  })
  const { crop, flip, greyscale, batch, seed, strength } = values
  const at = nearest(strength)

  const stages = useMemo(
    () => [
      contentStage<undefined, AugmentationResult>({
        name: 'augmenting and matching views',
        module: 'self-supervision/_shared/augmentation-study',
        fn: 'augmentationShortcuts',
        input: (): AugmentationInput => ({ crop, flip, greyscale, batch, seed }),
      }),
    ],
    [crop, flip, greyscale, batch, seed],
  )
  const job = useJob<AugmentationResult>({ stages, inputs: [crop, flip, greyscale, batch, seed] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const made = run?.input
  const stale =
    made === undefined ||
    made.crop !== crop ||
    made.flip !== flip ||
    made.greyscale !== greyscale ||
    made.batch !== batch ||
    made.seed !== seed
  const opacity = stale ? 0.4 : 1
  const chance = 1 / batch

  const buildAccuracy = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'chance, 1/B', x: [0, 1], y: [chance, chance], colour: t.muted, dash: 'dotted', width: 1 },
            ...(run
              ? [
                  {
                    name: 'colour-histogram encoder',
                    x: run.strengths,
                    y: run.colour,
                    colour: t.tab0,
                    markers: true,
                    opacity,
                  },
                  {
                    name: 'raw-pixel encoder',
                    x: run.strengths,
                    y: run.pixels,
                    colour: t.tab1,
                    markers: true,
                    opacity,
                  },
                ]
              : []),
          ]),
          ...(run
            ? [
                points([
                  {
                    name: 'at this strength',
                    x: [STRENGTHS[at] ?? 0, STRENGTHS[at] ?? 0],
                    y: [run.colour[at] ?? 0, run.pixels[at] ?? 0],
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 9,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'partner found among B views',
          x: { label: 'colour-jitter strength s', limits: [0, 1] },
          y: { label: 'top-1 accuracy', limits: [0, 1] },
        },
      ),
    [run, at, chance, opacity, t],
  )

  const buildViews = useCallback(
    (fig: Figure) => {
      const shown = run?.examples[at]
      const layers = shown
        ? shown.flatMap((views, v) =>
            views.map((img, i) =>
              image(img, { x: [i * GAP, i * GAP + 1], y: [(1 - v) * GAP, (1 - v) * GAP + 1], opacity }),
            ),
          )
        : []
      return cartesian(
        [
          ...layers,
          points([
            {
              name: 'view labels',
              x: [-0.05, -0.05],
              y: [GAP + 0.5, 0.5],
              labels: ['view 1', 'view 2'],
              labelPosition: 'left',
              symbol: 'none',
              colour: t.fg,
            },
          ]),
        ],
        {
          figure: fig,
          title: `two views of ${EXAMPLES} sources at s = ${formatNumber(STRENGTHS[at] ?? 0)}`,
          aspect: 'equal',
          legend: false,
          x: { limits: [-0.6, EXAMPLES * GAP], show: false, splitLine: false },
          y: { limits: [-0.05, 2 * GAP], show: false, splitLine: false },
        },
      )
    },
    [run, at, opacity, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Each augmentation closes a shortcut"
      caption={`Each of B source images (${SOURCE_SIZE} by ${SOURCE_SIZE} pixels, two shapes painted in a random foreground and background colour) gets two views: a random square crop, a random left-right flip, and a colour jitter of strength s (brightness, contrast and saturation scaled by up to 0.8 s either way, hue turned by up to 0.2 s of a full turn). Two encoders that learn nothing then attempt the contrastive task: for every first view, find its partner among the B second views. The raw-pixel encoder compares centred grey pixels; the colour-histogram encoder compares 64-bin colour histograms. Drag the vertical line to set the jitter strength; the right panel shows views at that strength. With no augmentation both encoders find every partner. Cropping and flipping drop the raw-pixel encoder to near chance, but colour histograms still match most views. Colour jitter removes that second shortcut: from s = 0.5 the colour-histogram encoder is near chance too, and an encoder can solve the task only by recognising the shapes.`}
      controls={
        <>
          <NumberField
            label="crop side (fraction of the image)"
            value={crop}
            onChange={(v) => set({ crop: v })}
            min={0.25}
            max={1}
            step={0.05}
            ladder={[0.4, 0.5, 0.75, 1]}
          />
          <Toggle label="random flip" value={flip} onChange={(v) => set({ flip: v })} />
          <Toggle label="random greyscale (p = 0.2)" value={greyscale} onChange={(v) => set({ greyscale: v })} />
          <NumberField
            label="sources B"
            value={batch}
            onChange={(v) => set({ batch: v })}
            min={8}
            max={256}
            integer
            ladder={[16, 64, 256]}
            slider={false}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} integer />
        </>
      }
      readouts={[
        { label: 'crop side', value: `${Math.max(4, Math.min(SOURCE_SIZE, Math.round(crop * SOURCE_SIZE)))} px` },
        { label: 'chance', value: formatNumber(chance) },
        {
          label: 'colour-histogram encoder',
          value: run ? formatNumber(run.colour[at] ?? 0) : job.phase === 'error' ? 'failed' : '…',
        },
        {
          label: 'raw-pixel encoder',
          value: run ? formatNumber(run.pixels[at] ?? 0) : job.phase === 'error' ? 'failed' : '…',
        },
      ]}
    >
      <div className="grid gap-3 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={1.3}
          build={buildAccuracy}
          overlay={
            <DraggableLine
              axis="x"
              value={STRENGTHS[at] ?? 0}
              min={0}
              max={1}
              label="colour-jitter strength"
              colour={t.fg}
              onChange={(v) => set({ strength: STRENGTHS[nearest(v)] ?? 0 })}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={1.3} build={buildViews} />
      </div>
    </FigureFrame>
  )
}
