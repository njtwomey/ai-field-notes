import { useCallback, useMemo, useState } from 'react'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { contentStage } from '@/workers/stage'
import { SIDE, TEST_SHIFTS, type AugmentationInput, type AugmentationStudy } from '../_shared/augmentation-run'

const CELLS = Array.from({ length: SIDE }, (_, i) => i)

/** One glyph as a small image; rows are flipped because heatmap row 0 is drawn at the bottom. */
function Glyph({ image, label }: { image: number[][]; label: string }) {
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap([...image].reverse(), {
            x: CELLS,
            y: CELLS,
            ramp: palette.sequential,
            range: [0, 1],
            colourBar: false,
          }),
        ],
        {
          // No axes are drawn, so the figure keeps no padding for them: the glyph fills the chart.
          figure: { ...fig, padding: { top: 0, right: 0, bottom: 0, left: 0 } },
          aspect: 'equal',
          x: { limits: [-0.5, SIDE - 0.5], show: false },
          y: { limits: [-0.5, SIDE - 0.5], show: false },
        },
      ),
    [image],
  )
  return (
    <div className="min-w-0">
      <ResponsiveChart square build={build} />
      <p className="text-center text-xs text-muted-foreground">{label}</p>
    </div>
  )
}

/** Random-shift augmentation on digit glyphs: what the network sees, and its accuracy on shifted test digits. */
export function ShiftAugmentation() {
  const t = useTokens()
  const { values, set } = useParams({ padding: 3, perClass: 10, epochs: 150, learningRate: 0.01, seed: 1 })
  const input = useMemo((): AugmentationInput => ({ ...values }), [values])
  const stages = useMemo(
    () => [
      contentStage<undefined, AugmentationStudy>({
        name: 'training',
        module: 'training/_shared/augmentation-run',
        fn: 'study',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<AugmentationStudy>({ stages, inputs: [input] })
  const [last, setLast] = useState<AugmentationStudy | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const result = finished ?? last
  const status =
    job.phase === 'running'
      ? `training… ${Math.round(100 * job.progress)}%`
      : job.phase === 'error'
        ? `training failed: ${String(job.error)}`
        : 'done'

  const buildAccuracy = useCallback(
    (fig: Figure) =>
      cartesian(
        result
          ? [
              lines([
                { name: 'trained on stored images', x: result.shifts, y: result.plain, colour: t.tab0, markers: true },
                {
                  name: `trained with shifts up to ${values.padding} px`,
                  x: result.shifts,
                  y: result.augmented,
                  colour: t.tab1,
                  markers: true,
                },
                {
                  name: 'largest training shift',
                  x: [values.padding, values.padding],
                  y: [0, 1],
                  colour: t.muted,
                  dash: 'dashed',
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'largest test shift (pixels)', limits: [0, TEST_SHIFTS[TEST_SHIFTS.length - 1] ?? 4] },
          y: { label: 'test accuracy', limits: [0, 1] },
        },
      ),
    [result, values.padding, t],
  )

  const pair = (k: number) =>
    result ? `${formatNumber(result.plain[k] ?? NaN)} / ${formatNumber(result.augmented[k] ?? NaN)}` : '…'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Shift augmentation on digit glyphs"
      caption={`A multilayer perceptron with one hidden layer of 64 units, trained by full-batch Adam on ${10 * values.perClass} centred ${SIDE} × ${SIDE} digit glyphs, once on the stored images and once with every image shifted afresh at each step by up to ${values.padding} pixels in each direction (a random crop of the image padded with zeros). Top: one training glyph and seven shifted copies the augmented network trains on. Bottom: accuracy on 1000 test glyphs, each shifted at random by up to the given number of pixels. The plain network has no notion of translation and fails once the digits move by two pixels. The augmented network is invariant to the shifts it was shown and no further.`}
      controls={
        <>
          <NumberField
            label="training shift (pixels)"
            value={values.padding}
            onChange={(v) => set({ padding: v })}
            min={0}
            max={4}
            integer
          />
          <NumberField
            label="glyphs per digit"
            value={values.perClass}
            onChange={(v) => set({ perClass: v })}
            min={1}
            max={50}
            integer
            ladder={[1, 3, 10, 30]}
          />
          <NumberField
            label="epochs"
            value={values.epochs}
            onChange={(v) => set({ epochs: v })}
            min={10}
            max={1000}
            integer
            ladder={[50, 150, 400]}
          />
          <NumberField
            label="learning rate"
            value={values.learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={1e-4}
            max={0.1}
            log
            ladder={[0.003, 0.01, 0.03]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'accuracy, unshifted test (plain / augmented)', value: pair(0) },
        { label: 'accuracy, shifts up to 2 px', value: pair(2) },
        { label: 'accuracy, shifts up to 4 px', value: pair(4) },
        { label: 'status', value: status },
      ]}
    >
      <div className="flex flex-col gap-4">
        <div className="grid grid-cols-4 gap-2 sm:grid-cols-8">
          {(result?.gallery ?? []).map((image, k) => (
            <Glyph key={k} image={image} label={k === 0 ? `stored '${result?.galleryLabel ?? ''}'` : `copy ${k}`} />
          ))}
        </div>
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={350 / 280} build={buildAccuracy} />
      </div>
    </FigureFrame>
  )
}
