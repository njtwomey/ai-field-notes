import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points as pointLayer, rug, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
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
import { formatNumber, type Tokens } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { linspace, toFlat } from 'omai-engine/tensor'
import { logRatio, type Shift } from '../_shared/ratio'
import { METHODS, SIZES } from './race'
import type { RaceFrame, RaceInput } from './race.stage'

const LO = -4
const HI = 5
const X = toFlat(linspace(LO, HI, 241))
const ERROR_RANGE: [number, number] = [1e-3, 1e2]
const LOG_R_RANGE: [number, number] = [-8, 4]
const clip = (v: number, [lo, hi]: [number, number]) => Math.min(hi, Math.max(lo, v))
const NONE: RaceFrame[] = []

type Metric = 'squared' | 'kl'
const METRICS: { value: Metric; label: string }[] = [
  { value: 'squared', label: 'squared error ½ E_q[(r̂ − r)²]' },
  { value: 'kl', label: 'KL error, from p to r̂ q' },
]

/** Palette slot k of the site's categorical palette. */
const slotColour = (t: Tokens, k: number): string => [t.tab0, t.tab1, t.tab2, t.tab3][k] ?? t.fg

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * Four estimators of the same ratio from nested samples of growing size, scrubbed by sample size: dividing kernel
 * density estimates, logistic regression on Gaussian bumps, KLIEP and uLSIF, the last three with the same kernel width.
 */
export function EstimatorRace() {
  const t = useTokens()
  const { values, set } = useParams({ metric: 'squared' as Metric, mean: 1, sd: 0.6, sigma: 0.5, seed: 1 })
  const { metric, mean, sd, sigma, seed } = values
  const shift: Shift = useMemo(() => ({ mean, sd }), [mean, sd])

  // About a second of fitting per setting, so the race runs in the stage worker.
  const stages = useMemo(() => {
    const input: RaceInput = { seed, shift, sigma, xs: X }
    return [
      contentStage<undefined, RaceFrame[]>({
        name: 'racing',
        module: 'comparing-density-ratio-estimators/race',
        fn: 'race',
        input: () => input,
      }),
    ]
  }, [seed, shift, sigma])
  const job = useJob<RaceFrame[]>({ stages, inputs: [seed, shift, sigma] })
  const frames = useLastResult(job.phase === 'done' ? job.result : undefined, NONE)
  const stale = job.phase === 'running'

  // The walk-through restarts at the smallest sample whenever the race is recomputed.
  const pb = usePlayback(Math.max(frames.length, 1))
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [frames, pause, seek])
  const k = Math.min(pb.frame, Math.max(frames.length - 1, 0))
  const frame = frames[k] as RaceFrame | undefined

  const truth = useMemo(() => X.map((x) => logRatio(x, shift)), [shift])
  // Each estimator's error at every size, clipped to the chart.
  const curves = useMemo(
    () => METHODS.map((_, m) => frames.map((f) => clip(f.errors[m][metric], ERROR_RANGE))),
    [frames, metric],
  )

  const buildRatio = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = [
        lines([
          { name: 'log r(x)', x: X, y: truth, colour: t.fg, width: 2, dash: 'dashed' },
          ...(frame
            ? METHODS.map((name, m) => ({
                name,
                x: X,
                y: frame.logR[m].map((v) => clip(v, [LOG_R_RANGE[0] - 2, LOG_R_RANGE[1] + 2])),
                colour: slotColour(t, m),
                width: 2,
                opacity: stale ? 0.4 : 1,
              }))
            : []),
        ]),
      ]
      if (frame) {
        layers.push(rug(frame.xq, { name: 'q sample', colour: t.muted }))
        layers.push(rug(frame.xp, { name: 'p sample', colour: t.fg }))
      }
      return cartesian(layers, {
        figure: fig,
        x: { label: 'x', limits: [LO, HI] },
        y: { label: 'log r(x)', limits: LOG_R_RANGE },
      })
    },
    [truth, frame, stale, t],
  )

  const buildErrors = useCallback(
    (fig: Figure) =>
      cartesian(
        frames.length > 0
          ? [
              lines(
                METHODS.map((name, m) => ({
                  name,
                  x: SIZES,
                  y: curves[m],
                  colour: slotColour(t, m),
                  width: 2,
                  opacity: stale ? 0.4 : 1,
                })),
              ),
              pointLayer(
                METHODS.map((name, m) => ({
                  name,
                  x: [frames[k].n],
                  y: [curves[m][k]],
                  colour: slotColour(t, m),
                  size: 8,
                })),
              ),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'points in each sample', scale: 'log', limits: [SIZES[0], SIZES[SIZES.length - 1]] },
          y: { label: 'error', scale: 'log', limits: ERROR_RANGE },
        },
      ),
    [frames, curves, k, stale, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Four estimators as the samples grow"
      caption="Left: each estimator's log r̂ at the current sample size against the true log ratio (dashed), with the two samples as rugs. Right: each estimator's error against the size of each sample, on log scales, with the current size marked; errors beyond the chart sit on its edge. Play to grow both samples from 10 to 1000 points; each larger sample contains the smaller ones. Dividing kernel density estimates fails in the tails while the samples are small. uLSIF, whose penalty is cross-validated, is steady from the start; KLIEP and logistic regression, unpenalised or barely penalised, overfit small samples. Switch the error between the squared error, which weights mistakes by q, and the Kullback–Leibler error, which weights the log ratio by p."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <Select label="error" value={metric} options={METRICS} onChange={(v) => set({ metric: v })} />
            <NumberField
              label="mean of p"
              value={mean}
              onChange={(v) => set({ mean: v })}
              min={-2}
              max={3}
              step={0.05}
            />
            <NumberField
              label="standard deviation of p"
              value={sd}
              onChange={(v) => set({ sd: v })}
              min={0.3}
              max={1.6}
              step={0.05}
            />
            <NumberField
              label="kernel width σ (shared)"
              value={sigma}
              onChange={(v) => set({ sigma: v })}
              min={0.15}
              max={1.5}
              step={0.05}
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={999}
              integer
              slider={false}
            />
          </div>
          <Player
            controller={pb}
            stamp={(f) => (frames.length > 0 ? `${frames[Math.min(f, frames.length - 1)].n} points` : 'racing…')}
          />
        </div>
      }
      readouts={[
        { label: 'points in each sample', value: frame ? String(frame.n) : '—' },
        ...METHODS.map((name, m) => ({ label: name, value: frame ? formatNumber(frame.errors[m][metric]) : '—' })),
        { label: "uLSIF's cross-validated λ", value: frame ? formatNumber(frame.lambda) : '—' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 320} narrowAspect={350 / 320} build={buildRatio} />
        <ResponsiveChart className="min-w-0" aspect={720 / 320} narrowAspect={350 / 320} build={buildErrors} />
      </div>
    </FigureFrame>
  )
}
