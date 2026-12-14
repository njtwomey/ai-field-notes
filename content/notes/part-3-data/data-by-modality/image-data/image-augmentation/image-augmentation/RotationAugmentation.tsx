import { useCallback, useMemo, useState } from 'react'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { contentStage } from '@/workers/stage'
import { SIDE, TEST_ANGLES, type RotationInput, type RotationStudy } from '../_shared/rotation-study'

const CELLS = Array.from({ length: SIDE }, (_, i) => i)
const LARGEST = TEST_ANGLES[TEST_ANGLES.length - 1] ?? 180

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

/** Rotation augmentation on digit glyphs: invariance up to the training angle, and the 6 and 9 it confuses at 180°. */
export function RotationAugmentation() {
  const t = useTokens()
  const { values, set } = useParams({ maxAngle: 30, perClass: 10, epochs: 150, learningRate: 0.01, seed: 1 })
  const input = useMemo((): RotationInput => ({ ...values }), [values])
  const stages = useMemo(
    () => [
      contentStage<undefined, RotationStudy>({
        name: 'training',
        module: 'image-augmentation/_shared/rotation-study',
        fn: 'study',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<RotationStudy>({ stages, inputs: [input] })
  const [last, setLast] = useState<RotationStudy | undefined>(undefined)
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
        [
          lines([
            { name: 'chance', x: [0, LARGEST], y: [0.1, 0.1], colour: t.muted, dash: 'dotted', width: 1 },
            ...(result
              ? [
                  {
                    name: 'trained on stored images',
                    x: result.angles,
                    y: result.plain,
                    colour: t.tab0,
                    markers: true,
                  },
                  {
                    name: `trained with rotations up to $\\pm ${values.maxAngle}^\\circ$`,
                    x: result.angles,
                    y: result.augmented,
                    colour: t.tab1,
                    markers: true,
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'rotation of the test digits (degrees)', limits: [0, LARGEST] },
          y: { label: 'test accuracy', limits: [0, 1] },
        },
      ),
    [result, values.maxAngle, t],
  )

  const pair = (k: number) =>
    result ? `${formatNumber(result.plain[k] ?? NaN)} / ${formatNumber(result.augmented[k] ?? NaN)}` : '…'
  const at45 = TEST_ANGLES.indexOf(45)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Rotation augmentation on digit glyphs"
      caption={`A multilayer perceptron with one hidden layer of 64 units, trained by full-batch Adam on ${10 * values.perClass} ${SIDE} × ${SIDE} digit glyphs, once on the stored images and once with every image turned afresh at each step by an angle drawn uniformly from $[-\\theta, \\theta]$. Top: a training 6 and seven turned copies the augmented network trains on. Bottom: accuracy on 500 test glyphs, each turned by the angle on the horizontal axis, clockwise or anticlockwise at random. Drag the vertical line to set $\\theta$; the networks retrain in a few seconds. The augmented network keeps its accuracy up to about $\\theta$ and loses it beyond. At $\\theta = 180^\\circ$ its accuracy is nearly flat in the test angle, but lower on upright digits, and it reads about a third of upright 6s and 9s as the other digit, because a half turn maps one onto the other.`}
      controls={
        <>
          <NumberField
            label="largest training angle $\theta$ (degrees)"
            value={values.maxAngle}
            onChange={(v) => set({ maxAngle: v })}
            min={0}
            max={180}
            integer
            ladder={[15, 30, 60, 90, 180]}
          />
          <NumberField
            label="glyphs per digit"
            value={values.perClass}
            onChange={(v) => set({ perClass: v })}
            min={1}
            max={30}
            integer
            ladder={[3, 10, 30]}
          />
          <NumberField
            label="epochs"
            value={values.epochs}
            onChange={(v) => set({ epochs: v })}
            min={10}
            max={600}
            integer
            ladder={[50, 150, 300]}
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
        { label: 'accuracy, upright (plain / augmented)', value: pair(0) },
        { label: 'accuracy, turned 45°', value: pair(at45) },
        {
          label: '6 and 9 read as the other',
          value: result ? `${formatNumber(result.swapPlain)} / ${formatNumber(result.swapAugmented)}` : '…',
        },
        { label: 'status', value: status },
      ]}
    >
      <div className="flex flex-col gap-4">
        <div className="grid grid-cols-4 gap-2 sm:grid-cols-8">
          {(result?.gallery ?? []).map((image, k) => (
            <Glyph
              key={k}
              image={image}
              label={k === 0 ? 'stored 6' : `${Math.round(result?.galleryAngles[k] ?? 0)}°`}
            />
          ))}
        </div>
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 280}
          narrowAspect={350 / 280}
          build={buildAccuracy}
          overlay={
            <DraggableLine
              axis="x"
              value={values.maxAngle}
              min={0}
              max={LARGEST}
              label="largest training angle"
              colour={t.tab2}
              onChange={(v) => set({ maxAngle: Math.round(v / 5) * 5 })}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
