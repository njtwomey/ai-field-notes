import { useCallback, useEffect, useMemo, useState } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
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
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { FREQUENCY, N_POINTS, stoppingRule, type CurveInput, type CurveStudy } from '../_shared/early-stopping-run'

const LOSS_RANGE: [number, number] = [1e-3, 3]
const clampLoss = (v: number) => Math.min(Math.max(v, LOSS_RANGE[0]), LOSS_RANGE[1])
/** The most frames the player steps through; longer runs are sampled at evenly spaced epochs. */
const MAX_FRAMES = 241

/** Training, validation and test curves of one run, with the epoch early stopping returns and the epoch it stops at. */
export function ValidationPatience() {
  const t = useTokens()
  const { values, set } = useParams({
    patience: 5,
    every: 10,
    epochs: 1000,
    learningRate: 0.01,
    width: 64,
    noise: 0.3,
    seed: 1,
  })
  const input = useMemo(
    (): CurveInput => ({
      noise: values.noise,
      width: values.width,
      epochs: values.epochs,
      learningRate: values.learningRate,
      seed: values.seed,
    }),
    [values.noise, values.width, values.epochs, values.learningRate, values.seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, CurveStudy>({
        name: 'training',
        module: 'training/_shared/early-stopping-run',
        fn: 'study',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<CurveStudy>({ stages, inputs: [input] })
  // Keep showing the last finished run while the next one trains.
  const [last, setLast] = useState<CurveStudy | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const run = finished ?? last
  const status =
    job.phase === 'running'
      ? `training… ${Math.round(100 * job.progress)}%`
      : job.phase === 'error'
        ? `training failed: ${String(job.error)}`
        : 'done'

  // The player steps through the recorded epochs of the run (sampled to at most MAX_FRAMES).
  const frameEpochs = useMemo(() => {
    const last = run ? run.fits.length - 1 : 0
    const n = Math.min(last + 1, MAX_FRAMES)
    return n <= 1 ? [0] : Array.from({ length: n }, (_, i) => Math.round((i * last) / (n - 1)))
  }, [run])
  const playback = usePlayback(frameEpochs.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const shown = frameEpochs[Math.min(playback.frame, frameEpochs.length - 1)] ?? 0

  const rule = useMemo(
    () => (run ? stoppingRule(run.validation, values.every, values.patience) : undefined),
    [run, values.every, values.patience],
  )
  const lowestTest = useMemo(() => {
    if (!run || run.test.length === 0) return undefined
    let at = 0
    run.test.forEach((v, e) => {
      if (v < (run.test[at] ?? Infinity)) at = e
    })
    return { at, value: run.test[at] ?? NaN }
  }, [run])

  const buildCurves = useCallback(
    (fig: Figure) => {
      const epochs = run?.epochs ?? []
      return cartesian(
        run && rule
          ? [
              band([
                {
                  name: 'patience window',
                  x: [rule.best, rule.stop],
                  lower: [LOSS_RANGE[0], LOSS_RANGE[0]],
                  upper: [LOSS_RANGE[1], LOSS_RANGE[1]],
                  colour: t.muted,
                  opacity: 0.15,
                },
              ]),
              lines([
                { name: 'training loss', x: epochs, y: run.train.map(clampLoss), colour: t.tab0 },
                { name: 'validation loss', x: epochs, y: run.validation.map(clampLoss), colour: t.tab1 },
                { name: 'distance to the true function', x: epochs, y: run.test.map(clampLoss), colour: t.tab2 },
                {
                  name: 'stop',
                  x: [rule.stop, rule.stop],
                  y: LOSS_RANGE,
                  colour: t.fg,
                  dash: 'dashed',
                },
                { name: 'epoch shown', x: [shown, shown], y: LOSS_RANGE, colour: t.muted, dash: 'dotted' },
              ]),
              points([
                {
                  name: 'returned checkpoint',
                  x: [rule.best],
                  y: [clampLoss(run.validation[rule.best] ?? NaN)],
                  colour: t.fg,
                  symbol: 'diamond',
                  size: 10,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'epoch', limits: [0, values.epochs] },
          y: { label: 'mean squared error', scale: 'log', limits: LOSS_RANGE },
        },
      )
    },
    [run, rule, shown, values.epochs, t],
  )

  const buildFits = useCallback(
    (fig: Figure) =>
      cartesian(
        run && rule
          ? [
              lines([
                { name: 'true function', x: run.grid, y: run.truth, colour: t.muted, dash: 'dashed' },
                { name: 'last epoch', x: run.grid, y: run.fits[run.fits.length - 1] ?? [], colour: t.tab1 },
                { name: 'returned checkpoint', x: run.grid, y: run.fits[rule.best] ?? [], colour: t.tab0, width: 2.5 },
                { name: 'epoch shown', x: run.grid, y: run.fits[shown] ?? [], colour: t.fg, width: 1.5 },
              ]),
              points([{ name: 'training data', x: run.x, y: run.y, colour: t.fg }]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'x', limits: [0, 1] },
          y: { label: 'y', limits: [-2, 2] },
        },
      ),
    [run, rule, shown, t],
  )

  const at = (series: number[] | undefined, e: number | undefined) =>
    series && e !== undefined ? formatNumber(series[e] ?? NaN) : '…'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Early stopping on a validation curve"
      caption={`A network with two hidden tanh layers of width ${values.width} is trained by full-batch Adam on ${N_POINTS} noisy points of ${FREQUENCY} periods of a sine; another ${N_POINTS} points drawn the same way are the validation set. Every model and update is the engine's, and the stopping rule is that of its early-stopping callback. Left: the training loss, the validation loss and the mean squared distance of the network from the true function, after each epoch, on a log scale. The validation loss is evaluated every $k$ epochs; the diamond is the evaluation with the lowest validation loss before training stops, and the dashed line is where it stops, $P$ evaluations later (the shaded patience window). Right: the network at the returned checkpoint, at the last epoch and at the epoch shown. Play to watch the network train: the dotted line on the left marks the epoch shown. Changing $P$ or $k$ re-reads the same run; the other fields retrain it.`}
      playback={playback}
      controls={
        <>
          <Player controller={playback} stamp={(f) => `epoch ${frameEpochs[f] ?? 0}`} />
          <NumberField
            label="patience $P$ (evaluations)"
            value={values.patience}
            onChange={(v) => set({ patience: v })}
            min={1}
            max={100}
            integer
            ladder={[1, 3, 5, 10, 20]}
          />
          <NumberField
            label="evaluate every $k$ epochs"
            value={values.every}
            onChange={(v) => set({ every: v })}
            min={1}
            max={100}
            integer
            ladder={[1, 5, 10, 25]}
          />
          <NumberField
            label="epochs"
            value={values.epochs}
            onChange={(v) => set({ epochs: v })}
            min={100}
            max={3000}
            integer
            ladder={[300, 1000, 2000]}
          />
          <NumberField
            label="learning rate"
            value={values.learningRate}
            onChange={(v) => set({ learningRate: v })}
            min={1e-4}
            max={0.1}
            log
            ladder={[0.001, 0.003, 0.01, 0.03]}
          />
          <NumberField
            label="hidden width"
            value={values.width}
            onChange={(v) => set({ width: v })}
            min={4}
            max={256}
            integer
            log
            ladder={[8, 16, 64, 128]}
          />
          <NumberField
            label="noise"
            value={values.noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={1}
            step={0.05}
            ladder={[0.1, 0.3, 0.5]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'returned checkpoint (epoch)', value: rule ? String(rule.best) : '…' },
        { label: 'training stops at (epoch)', value: rule ? (rule.stopped ? String(rule.stop) : 'never') : '…' },
        { label: 'validation loss at the checkpoint', value: at(run?.validation, rule?.best) },
        { label: 'distance to truth at the checkpoint', value: at(run?.test, rule?.best) },
        { label: 'distance to truth at the last epoch', value: at(run?.test, run ? run.test.length - 1 : undefined) },
        {
          label: 'lowest distance to truth (epoch)',
          value: lowestTest ? `${formatNumber(lowestTest.value)} (${lowestTest.at})` : '…',
        },
        { label: 'status', value: status },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 480} build={buildCurves} />
        <ResponsiveChart className="min-w-0" aspect={720 / 480} build={buildFits} />
      </div>
    </FigureFrame>
  )
}
