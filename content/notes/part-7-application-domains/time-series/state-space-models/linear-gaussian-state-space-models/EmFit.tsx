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
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { zeroRange } from '../../_shared/figure-helpers'
import { contentStage } from '@/workers/stage'
import { type EmFitInput, type EmFitResult, ITERATIONS, SHOWN, START, TRUTH } from './em-fit.stage'

const TIME = Array.from({ length: SHOWN }, (_, t) => t + 1)
const ITS = Array.from({ length: ITERATIONS + 1 }, (_, i) => i)
/** Player frames per EM iteration: the smoothed state moves smoothly between iterations. */
const SUB = 2
const FRAMES = ITERATIONS * SUB + 1

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

export function EmFit() {
  const t = useTokens()
  const { values, set } = useParams({ seed: 7 })

  // EM runs in the stage worker (about 3 s on the engine); a new seed replaces the run.
  const stages = useMemo(
    () => [
      contentStage<undefined, EmFitResult>({
        name: 'fitting',
        module: 'linear-gaussian-state-space-models/em-fit',
        fn: 'emFit',
        input: (): EmFitInput => ({ seed: values.seed }),
      }),
    ],
    [values.seed],
  )
  const job = useJob<EmFitResult>({ stages, inputs: [values.seed] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const fitting = job.phase === 'running'

  // Frame f is iteration f/SUB; a new run restarts the walk-through at the start values.
  const playback = usePlayback(FRAMES, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const pos = Math.min(playback.frame, FRAMES - 1) / SUB
  const k = Math.floor(pos)
  const frac = pos - k
  const lerp = (a: number[], i: number) => a[i] + (frac > 0 ? frac * (a[i + 1] - a[i]) : 0)
  const now = run?.history[k]
  const logLikAt =
    run === undefined
      ? undefined
      : lerp(
          run.history.map((h) => h.logLik),
          k,
        )
  // The E-step at iteration k (from the worker): the smoothed state under that iteration's parameters.
  const smoothed = useMemo(() => {
    if (run === undefined) return []
    const a = run.smoothed[k]
    const b = run.smoothed[Math.min(k + 1, ITERATIONS)]
    return a.map((v, i) => v + frac * (b[i] - v))
  }, [run, k, frac])

  const stateRange = useHeldRange(
    fitRange([...(run?.x.slice(0, SHOWN) ?? []), ...(run?.truth.slice(0, SHOWN) ?? [])], [-3, 3], 0.04),
  )
  const llRange = useHeldRange(fitRange(run?.history.map((h) => h.logLik) ?? [], [-400, -350], 0.04))
  const paramRange = useHeldRange(
    zeroRange([...(run?.history.flatMap((h) => [h.a, h.q, h.r]) ?? []), TRUTH.a, TRUTH.q, TRUTH.r]),
  )

  const buildState = useCallback(
    (fig: Figure) =>
      cartesian(
        run === undefined
          ? []
          : [
              points([{ name: 'observations', x: TIME, y: run.x.slice(0, SHOWN), colour: t.muted, size: 5 }]),
              lines([
                { name: 'true state', x: TIME, y: run.truth.slice(0, SHOWN), colour: t.fg },
                {
                  name: 'smoothed state at iteration $k$',
                  x: TIME,
                  y: smoothed,
                  colour: t.tab0,
                  ...(fitting ? { opacity: 0.4 } : {}),
                },
              ]),
            ],
        { figure: fig, x: { label: '$t$', limits: [1, SHOWN] }, y: { label: 'state', limits: stateRange } },
      ),
    [run, smoothed, fitting, t, stateRange],
  )
  const buildLikelihood = useCallback(
    (fig: Figure) =>
      cartesian(
        run === undefined || now === undefined
          ? []
          : [
              lines([{ name: 'log-likelihood', x: ITS, y: run.history.map((h) => h.logLik), colour: t.tab0 }]),
              points([{ name: 'iteration $k$', x: [pos], y: [logLikAt ?? now.logLik], colour: t.fg }]),
            ],
        {
          figure: fig,
          x: { label: 'iteration', limits: [0, ITERATIONS] },
          y: { label: 'log-likelihood', limits: llRange },
        },
      ),
    [run, now, pos, logLikAt, t, llRange],
  )
  const buildParams = useCallback(
    (fig: Figure) => {
      const truth = (name: string, v: number, colour: string) => ({
        name,
        x: [0, ITERATIONS],
        y: [v, v],
        colour,
        dash: 'dashed' as const,
      })
      return cartesian(
        [
          lines([
            ...(run === undefined
              ? []
              : [
                  { name: '$a$', x: ITS, y: run.history.map((h) => h.a), colour: t.tab0 },
                  { name: '$q$', x: ITS, y: run.history.map((h) => h.q), colour: t.tab1 },
                  { name: '$r$', x: ITS, y: run.history.map((h) => h.r), colour: t.tab2 },
                ]),
            truth('true $a$', TRUTH.a, t.tab0),
            truth('true $q$', TRUTH.q, t.tab1),
            truth('true $r$', TRUTH.r, t.tab2),
          ]),
          ...(run === undefined
            ? []
            : [
                points([
                  {
                    name: 'iteration $k$',
                    x: [pos, pos, pos],
                    y: [
                      lerp(
                        run.history.map((h) => h.a),
                        k,
                      ),
                      lerp(
                        run.history.map((h) => h.q),
                        k,
                      ),
                      lerp(
                        run.history.map((h) => h.r),
                        k,
                      ),
                    ],
                    colour: t.fg,
                  },
                ]),
              ]),
        ],
        { figure: fig, x: { label: 'iteration', limits: [0, ITERATIONS] }, y: { label: 'value', limits: paramRange } },
      )
    },
    [run, pos, k, frac, t, paramRange],
  )

  const show = (v: number | undefined) => (v === undefined ? '—' : formatNumber(v))
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Fitting a linear-Gaussian model by EM"
      controls={
        <>
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={20}
            step={1}
            integer
          />
          <Player controller={playback} stamp={(f) => `EM iteration $k$ = ${Math.floor(f / SUB)}`} />
        </>
      }
      playback={playback}
      readouts={[
        { label: '$a$', value: show(now?.a) },
        { label: '$q$', value: show(now?.q) },
        { label: '$r$', value: show(now?.r) },
        { label: 'log-likelihood', value: show(now?.logLik) },
      ]}
      caption={`${fitting ? `Fitting… ${Math.round(100 * job.progress)}%. ` : ''}Data: 200 steps of $z_t = a z_{t-1} + w_t$, $x_t = z_t + v_t$ with $a$ = ${TRUTH.a}, $q$ = ${TRUTH.q}, $r$ = ${TRUTH.r}. EM starts from $a$ = ${START.a}, $q$ = ${START.q}, $r$ = ${START.r}. Each iteration runs the Kalman smoother (E-step) and then updates $a$, $q$ and $r$ in closed form (M-step). The log-likelihood rises at every iteration. It rises fast at first, as $a$ is corrected, then slowly, as EM trades process noise $q$ against measurement noise $r$: many $(q, r)$ pairs explain the data almost equally well. Play to watch the smoothed state and the parameters move iteration by iteration. With 200 points the maximum-likelihood estimates differ from the true values by sampling error.`}
    >
      <div className="space-y-4">
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.8} build={buildState} />
        <div className="grid gap-4 sm:grid-cols-2">
          <ResponsiveChart className="min-w-0" aspect={350 / 200} build={buildLikelihood} />
          <ResponsiveChart className="min-w-0" aspect={350 / 200} build={buildParams} />
        </div>
      </div>
    </FigureFrame>
  )
}
