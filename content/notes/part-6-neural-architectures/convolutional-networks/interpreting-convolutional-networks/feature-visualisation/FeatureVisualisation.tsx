import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  useJob,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { Visualisation, VisualiseInput } from '../_shared/cnn-runs.stage'
import { boxOutline, ImageTile, useTrainedCnn, type TileOutline } from '../_shared/figure-helpers'
import { C1, C2, conv2Field, imageAt, SHAPE_CLASSES, shapesSetup, SIZE, trainingSet } from '../_shared/small-cnn'

const UNITS = [
  ...SHAPE_CLASSES.map((s, c) => ({ value: `class-${c}`, label: `class score: ${s}` })),
  ...Array.from({ length: C2 }, (_, k) => ({ value: `channel-${k}`, label: `conv2 channel ${k}, centre unit` })),
]
const TOP = 6
/** The centre unit of a conv2 channel (row and column of its 8 × 8 map). */
const CENTRE = 4
const BLANK = new Float64Array(SIZE * SIZE)

/**
 * Activation maximisation on a small trained network: gradient ascent on the input, with an L2 penalty, jitter and
 * blur, scrubbed by a Player; beside it the first-layer filters and the training images that excite the unit most.
 */
export function FeatureVisualisation() {
  const t = useTokens()
  const { values: state, set } = useParams({
    steps: 120,
    rate: 0.02,
    unit: 'class-2',
    iterations: 150,
    stepSize: 0.05,
    l2: 0.05,
    jitter: 1,
    blur: 0.5,
  })
  const { steps, rate, unit, iterations, stepSize, l2, jitter, blur } = state
  const setup = useMemo(() => shapesSetup(steps, rate), [steps, rate])
  const training = useTrainedCnn(setup)
  const trained = training.trained

  const stages = useMemo(
    () => [
      contentStage<undefined, Visualisation>({
        name: 'gradient ascent on the input',
        module: 'interpreting-convolutional-networks/_shared/cnn-runs',
        fn: 'visualise',
        input: (): VisualiseInput | undefined =>
          trained && { setup, params: trained.params, unit, iterations, stepSize, l2, jitter, blur },
      }),
    ],
    [trained, setup, unit, iterations, stepSize, l2, jitter, blur],
  )
  const job = useJob<Visualisation>({ stages, inputs: [stages], active: trained !== undefined })
  const run = trained && job.phase === 'done' ? job.result : undefined

  const count = run ? run.images.length : 1
  const pb = usePlayback(count, { fps: 60 })
  const { seek } = pb
  useEffect(() => {
    seek(0)
  }, [run, seek])
  const at = Math.min(pb.frame, count - 1)

  const data = useMemo(() => trainingSet(setup), [setup])
  const filters = useMemo(() => {
    const w = trained?.params['0.weight']?.data
    if (!w) return null
    return { w, m: Math.max(...w.map(Math.abs)) }
  }, [trained])

  const isChannel = unit.startsWith('channel')
  const centreField = useMemo((): TileOutline[] => {
    const [f0, f1] = conv2Field(CENTRE)
    return isChannel ? [{ name: 'receptive field', ...boxOutline(f0, f1, f0, f1, SIZE) }] : []
  }, [isChannel])
  const topOutlines = useMemo(
    () =>
      (run?.top ?? []).map((s): TileOutline[] =>
        s.r >= 0 ? [{ name: 'receptive field', ...boxOutline(...conv2Field(s.r), ...conv2Field(s.c), SIZE) }] : [],
      ),
    [run],
  )

  const build = useCallback(
    (fig: Figure) =>
      cartesian(run ? [lines([{ name: 'f(x)', x: run.index, y: run.values, colour: t.tab0, width: 2 }])] : [], {
        figure: fig,
        legend: false,
        x: { label: 'gradient-ascent step', limits: [0, Math.max(1, count - 1)] },
        y: { label: 'unit value f(x)' },
      }),
    [run, count, t],
  )

  const image = run ? (run.images[at] ?? BLANK) : BLANK
  const trainingLabel = training.done
    ? `${steps} steps done`
    : `step ${Math.round(training.progress * steps)} of ${steps}`
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Activation maximisation on a small trained network"
      playback={pb}
      controls={
        <>
          <NumberField
            label="Adam steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={600}
            integer
            ladder={[60, 120, 240]}
            slider={false}
          />
          <NumberField
            label="learning rate"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.001}
            max={0.5}
            ladder={[0.005, 0.01, 0.02, 0.05]}
            slider={false}
          />
          <Select label="unit to maximise" value={unit} options={UNITS} onChange={(v) => set({ unit: v })} />
          <NumberField
            label="ascent steps"
            value={iterations}
            onChange={(v) => set({ iterations: v })}
            min={10}
            max={500}
            integer
            ladder={[50, 150, 300]}
            slider={false}
          />
          <NumberField
            label="step size η"
            value={stepSize}
            onChange={(v) => set({ stepSize: v })}
            min={0.001}
            max={1}
            ladder={[0.01, 0.05, 0.1]}
            slider={false}
          />
          <NumberField
            label="L2 weight λ"
            value={l2}
            onChange={(v) => set({ l2: v })}
            min={0}
            max={5}
            ladder={[0, 0.05, 0.2, 1]}
            slider={false}
          />
          <NumberField
            label="jitter (pixels)"
            value={jitter}
            onChange={(v) => set({ jitter: v })}
            min={0}
            max={4}
            integer
            ladder={[0, 1, 2]}
          />
          <NumberField
            label="blur σ (pixels)"
            value={blur}
            onChange={(v) => set({ blur: v })}
            min={0}
            max={2}
            step={0.1}
            ladder={[0, 0.5, 1]}
          />
        </>
      }
      caption="A network of two 3 × 3 convolutions, global average pooling and a linear layer is trained in the page on 16 × 16 images of discs, squares and crosses. Top left: the image found by gradient ascent on the input for the chosen unit, at the step the player shows; for a conv2 unit the box marks the 8 × 8 pixels it can see. Top right: the unit value at every step; drag the vertical line to scrub. Bottom: the six first-layer filters (diverging colour, pale at zero) and the six training images that excite the unit most (for a channel, the box marks where in the image its largest response sits). Set λ, jitter and blur to 0 to see unregularised ascent; a class score is an average over all positions, so its image repeats a motif across the frame."
      readouts={[
        { label: 'training', value: trainingLabel },
        {
          label: 'final training loss',
          value: trained?.losses.length ? formatNumber(trained.losses[trained.losses.length - 1]) : '—',
        },
        { label: 'unit value at this step', value: run ? formatNumber(run.values[at]) : '—' },
        { label: 'best training image', value: run?.top.length ? formatNumber(run.top[0].v) : '—' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-[1fr_2fr]">
        <ImageTile
          values={image}
          width={SIZE}
          height={SIZE}
          range={[0, 1]}
          title={`step ${run ? run.index[at] : 0}`}
          outlines={centreField}
          ariaLabel="Image found by activation maximisation"
        />
        <ResponsiveChart
          className="min-w-0"
          aspect={480 / 220}
          narrowAspect={720 / 280}
          label="Unit value against gradient-ascent step"
          build={build}
          overlay={
            run ? (
              <DraggableLine
                axis="x"
                value={at}
                min={0}
                max={count - 1}
                step={1}
                label="step"
                onChange={(v) => seek(Math.round(Math.min(count - 1, Math.max(0, v))))}
              />
            ) : undefined
          }
        />
      </div>
      <Player controller={pb} stamp={(i) => `ascent step ${run ? run.index[i] : 0}`} />
      <div className="mt-3 grid grid-cols-1 gap-4 md:grid-cols-2">
        <div>
          <div className="mb-1 text-xs text-muted-foreground">first-layer filters (3 × 3)</div>
          <div className="grid grid-cols-6 gap-2">
            {Array.from({ length: C1 }, (_, k) => (
              <ImageTile
                key={k}
                values={filters ? filters.w.slice(9 * k, 9 * k + 9) : new Float64Array(9)}
                width={3}
                height={3}
                scale="diverging"
                range={filters ? [-filters.m, filters.m] : [-1, 1]}
                title={`${k}`}
                ariaLabel={`First-layer filter ${k}`}
              />
            ))}
          </div>
        </div>
        <div>
          <div className="mb-1 text-xs text-muted-foreground">training images that excite the unit most</div>
          <div className="grid grid-cols-6 gap-2">
            {Array.from({ length: TOP }, (_, j) => {
              const s = run?.top[j]
              return (
                <ImageTile
                  key={j}
                  values={s ? imageAt(data.x, s.i) : BLANK}
                  width={SIZE}
                  height={SIZE}
                  range={[0, 1]}
                  title={s ? formatNumber(s.v) : ''}
                  outlines={topOutlines[j]}
                  ariaLabel={`Top-activating training image ${j + 1}`}
                />
              )
            })}
          </div>
        </div>
      </div>
    </FigureFrame>
  )
}
