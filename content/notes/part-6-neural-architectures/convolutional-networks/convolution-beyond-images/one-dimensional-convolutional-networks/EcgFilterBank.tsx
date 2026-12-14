import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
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
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { cdist } from 'omai-engine/numerics/geometry'
import { expit } from 'omai-engine/numerics/special'
import { fromStorage, item, toArray } from 'omai-engine/tensor'
import { conv1d } from 'omai-engine/nn'
import { contentStage } from '@/workers/stage'
import {
  detections,
  ecgTrace,
  type Event,
  K,
  logits,
  N_TEST,
  N_TRAIN,
  OFFSET,
  padToWindow,
  TEMPLATES,
} from './ecg-filter-bank'
import type { KeptStep, TrainingInput } from './ecg-training.stage'

/** Samples of the test trace drawn. */
const SHOWN = 600
const KINDS = ['normal', 'ectopic'] as const
type Bank = 'trained' | 'matched'
const BANKS: { value: Bank; label: string }[] = [
  { value: 'trained', label: 'trained kernels' },
  { value: 'matched', label: 'matched filters (the beat shapes)' },
]
const TIME = Array.from({ length: SHOWN }, (_, t) => t)
const TAPS = Array.from({ length: K }, (_, u) => u - OFFSET)
const TEMPLATE_WEIGHTS = fromStorage(Float64Array.from(TEMPLATES.flat()), [2, 1, K], 'float64')

const cosine = (a: readonly number[], b: readonly number[]) => 1 - item(cdist([a], [b], 'cosine'))

/** The last finished result, kept while a new run is in flight. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * A one-layer one-dimensional convolutional network on an electrocardiogram: two kernels of 64 taps, a bias each and
 * a sigmoid, trained to put a peak on every R peak of its kind of beat. The trained kernels are drawn against the
 * matched filters, the beat shapes themselves.
 */
export function EcgFilterBank() {
  const tk = useTokens()
  const { values, set } = useParams({
    kernels: 'trained' as Bank,
    noise: 0.08,
    steps: 300,
    rate: 0.02,
    decay: 0.0001,
  })
  const { kernels, noise, steps, rate, decay } = values

  const test = useMemo(() => {
    const trace = ecgTrace('one-dimensional-cnn/test', N_TEST, noise)
    return { trace, x: padToWindow(fromStorage(trace.x, [1, 1, N_TEST], 'float64')) }
  }, [noise])

  const every = Math.max(1, Math.round(steps / 30))
  const stages = useMemo(
    () => [
      contentStage<undefined, KeptStep[]>({
        name: 'training',
        module: 'one-dimensional-convolutional-networks/ecg-training',
        fn: 'trainFilterBank',
        input: (): TrainingInput => ({ noise, steps, rate, decay, every }),
      }),
    ],
    [noise, steps, rate, decay, every],
  )
  const job = useJob<KeptStep[]>({ stages, inputs: [noise, steps, rate, decay, every] })
  const finished = job.phase === 'done' ? job.result : undefined
  const states = useLastResult(finished) ?? []

  // The walk-through opens at step 0 and goes back there whenever a new run finishes.
  const playback = usePlayback(Math.max(states.length, 1), { fps: 60 })
  const { seek } = playback
  useEffect(() => {
    if (finished !== undefined) seek(0)
  }, [finished, seek])
  const current = states[Math.min(playback.frame, states.length - 1)] as KeptStep | undefined

  const view = useMemo(() => {
    const trained = kernels === 'trained' && current !== undefined
    const w = trained ? [current.w.slice(0, K), current.w.slice(K)] : TEMPLATES
    let channels: number[][]
    if (trained) {
      const p = {
        w: fromStorage(Float64Array.from(current.w), [2, 1, K], 'float64'),
        b: fromStorage(Float64Array.from(current.b), [2], 'float64'),
      }
      channels = (toArray(expit(logits(p, test.x))) as number[][][])[0]
    } else {
      channels = (toArray(conv1d(test.x, TEMPLATE_WEIGHTS)) as number[][][])[0]
    }
    // Each channel divided by its largest value on the test trace, so a peak above 0.5 is a detection.
    const scaled = channels.map((row) => {
      const top = Math.max(...row)
      return row.map((v) => v / top)
    })
    const found = [0, 1].map((c) => detections(channels[c], test.trace.events, c as 0 | 1))
    return { w, scaled, found, cos: [0, 1].map((c) => cosine(w[c], TEMPLATES[c])) }
  }, [kernels, current, test])

  const slots = useMemo(() => [tk.tab0, tk.tab1], [tk])

  const buildEcg = useCallback(
    (fig: Figure) => {
      const shown = test.trace.events.filter((e) => e.t < SHOWN)
      const amplitude = (e: Event) => test.trace.x[e.t]
      return cartesian(
        [
          lines([{ name: 'ECG', x: TIME, y: Array.from(test.trace.x.subarray(0, SHOWN)), colour: tk.muted }]),
          points(
            KINDS.flatMap((name, c) => {
              const ev = shown.filter((e) => e.kind === c)
              return ev.length
                ? [{ name: `${name} R peak`, x: ev.map((e) => e.t), y: ev.map(amplitude), colour: slots[c], size: 6 }]
                : []
            }),
          ),
        ],
        {
          figure: fig,
          x: { label: 'sample (60 per second)', limits: [0, SHOWN - 1] },
          y: { label: 'ECG (wander removed)' },
        },
      )
    },
    [tk, slots, test],
  )

  const buildChannels = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...KINDS.map((name, c) => ({
              name: `${name} channel`,
              x: TIME,
              y: view.scaled[c].slice(0, SHOWN),
              colour: slots[c],
            })),
            { x: [0, SHOWN - 1], y: [0.5, 0.5], colour: tk.fg, dash: 'dashed' as const, width: 1 },
          ]),
          points([
            { x: [SHOWN - 1], y: [0.5], symbol: 'none', labels: ['detection threshold'], labelPosition: 'left' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'sample (60 per second)', limits: [0, SHOWN - 1] },
          y: { label: 'response ÷ its maximum', limits: [-0.4, 1.1] },
        },
      ),
    [tk, slots, view],
  )

  const buildKernel = useCallback(
    (c: number) => (fig: Figure) => {
      // The template drawn at the kernel's norm, so the two are comparable by shape.
      const norm = Math.hypot(...view.w[c])
      return cartesian(
        [
          lines([
            { name: 'kernel', x: TAPS, y: view.w[c], colour: slots[c] },
            { name: 'beat shape', x: TAPS, y: TEMPLATES[c].map((v) => v * norm), colour: slots[c], dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'tap, relative to the R peak', limits: [-OFFSET - 1, K - OFFSET] },
          y: { label: c === 0 ? 'normal-beat kernel' : 'ectopic-beat kernel' },
        },
      )
    },
    [slots, view],
  )
  const buildNormal = useMemo(() => buildKernel(0), [buildKernel])
  const buildEctopic = useMemo(() => buildKernel(1), [buildKernel])

  const training = job.phase === 'running' ? `training… ${Math.round(job.progress * 100)}%` : undefined

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A learned filter bank on an electrocardiogram"
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <Select label="filter bank" value={kernels} options={BANKS} onChange={(v) => set({ kernels: v })} />
            <NumberField
              label="noise $\sigma$"
              value={noise}
              onChange={(v) => set({ noise: v })}
              min={0}
              max={0.4}
              ladder={[0, 0.08, 0.2, 0.3]}
            />
            <NumberField
              label="training steps"
              value={steps}
              onChange={(v) => set({ steps: v })}
              min={10}
              max={2000}
              integer
              ladder={[50, 150, 300, 600]}
            />
            <NumberField
              label="learning rate"
              value={rate}
              onChange={(v) => set({ rate: v })}
              min={0.001}
              max={0.2}
              log
              ladder={[0.005, 0.02, 0.05]}
            />
            <NumberField
              label="weight decay $\lambda$"
              value={decay}
              onChange={(v) => set({ decay: v })}
              min={0}
              max={0.1}
              ladder={[0, 0.0001, 0.001, 0.01]}
            />
          </div>
          <div className="w-full">
            <Player
              controller={playback}
              stamp={(f) => training ?? `step ${states[Math.min(f, states.length - 1)]?.t ?? 0} of ${steps}`}
            />
          </div>
        </div>
      }
      caption={`A one-dimensional convolutional layer with two kernels of ${K} taps, a bias each and a sigmoid, trained by Adam to put a peak on the R spike of every normal beat (blue channel) and every ectopic beat (orange channel) of a ${N_TRAIN}-sample synthetic electrocardiogram (60 samples per second, 30% ectopic beats). Top: the first ${SHOWN} samples of a separate test trace, with its R peaks marked by kind. Middle: the two output channels, each divided by its largest value on the test trace; a peak above the dashed line at 0.5 is a detection. Bottom: the two kernels (solid) against the matched filters, the beat shapes themselves (dashed, scaled to the kernel's norm). Play the training (it opens at step 0): the kernels start as noise, and the first steps already give them the shape of their beats. Switch the filter bank to the matched filters: the normal-beat filter also fires on every ectopic beat, which shares its large deflection. Raise the weight decay $\\lambda$ to 0.01 and the trained kernels become the matched filters (cosine near 0.9 and 1), false alarms included; at $\\lambda = 0.0001$ they keep the beat's main deflections, differ elsewhere, and fire on far fewer ectopic beats.`}
      readouts={[
        {
          label: 'normal beats found',
          value: `${view.found[0].found} of ${view.found[0].of}, ${view.found[0].falseAlarms} false alarms`,
        },
        {
          label: 'ectopic beats found',
          value: `${view.found[1].found} of ${view.found[1].of}, ${view.found[1].falseAlarms} false alarms`,
        },
        {
          label: 'cosine of each kernel with its beat shape',
          value: `${formatNumber(view.cos[0])}, ${formatNumber(view.cos[1])}`,
        },
        { label: 'training loss', value: kernels === 'trained' && current ? formatNumber(current.loss) : '–' },
        { label: 'weights', value: `2 × ${K} + 2 biases = ${2 * K + 2}` },
      ]}
    >
      <ResponsiveChart aspect={720 / 170} build={buildEcg} />
      <div className="mt-2">
        <ResponsiveChart aspect={720 / 150} build={buildChannels} />
      </div>
      <div className="mt-2 grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 170} narrowAspect={350 / 170} build={buildNormal} />
        <ResponsiveChart className="min-w-0" aspect={720 / 170} narrowAspect={350 / 170} build={buildEctopic} />
      </div>
    </FigureFrame>
  )
}
