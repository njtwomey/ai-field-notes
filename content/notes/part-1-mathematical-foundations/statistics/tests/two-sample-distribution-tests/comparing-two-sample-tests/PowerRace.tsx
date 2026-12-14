import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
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
import { formatNumber, type Tokens } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { ONE_D_TESTS, SHIFT_LABELS, type OneDTest, type ShiftKind } from '../_shared/twoSample'
import type { Experiment, RaceInput } from './power-race.stage'

const ALPHA = 0.05
const RESAMPLES = 99
const KINDS = (Object.keys(SHIFT_LABELS) as ShiftKind[]).map((value) => ({ value, label: SHIFT_LABELS[value] }))
const NONE: Experiment[] = []

const slotColour = (t: Tokens, k: number): string => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5][k] ?? t.fg

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * Power by simulation, one experiment at a time: each step draws a fresh pair of samples, runs all six tests, and
 * updates each test's share of rejections at α = 0.05. With δ = 0 the shares estimate the false-positive rate.
 */
export function PowerRace() {
  const tokens = useTokens()
  const { values, set } = useParams({ kind: 'scale' as ShiftKind, delta: 0.6, n: 40, reps: 100, seed: 1 })

  // The experiments run in the stage worker; a change of any setting replaces the run.
  const stages = useMemo(() => {
    const input: RaceInput = { ...values, resamples: RESAMPLES }
    return [
      contentStage<undefined, Experiment[]>({
        name: 'running experiments',
        module: 'comparing-two-sample-tests/power-race',
        fn: 'powerRace',
        input: () => input,
      }),
    ]
  }, [values])
  const job = useJob<Experiment[]>({ stages, inputs: [values] })
  const experiments = useLastResult(job.phase === 'done' ? job.result : undefined, NONE)
  const stale = job.phase === 'running'

  // The walk-through restarts at 0 experiments whenever the run changes.
  const playback = usePlayback(experiments.length + 1, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [experiments, pause, seek])
  const k = Math.min(playback.frame, experiments.length)

  // Running share of rejections after 1 … k experiments, per test.
  const shares = useMemo(() => {
    const share = (t: OneDTest) => {
      let hits = 0
      return experiments.slice(0, k).map((e, i) => {
        if (e.p[t] <= ALPHA) hits++
        return hits / (i + 1)
      })
    }
    return ONE_D_TESTS.map(share)
  }, [experiments, k])
  const last = k > 0 ? experiments[k - 1] : undefined

  const buildShares = useCallback(
    (fig: Figure) => {
      const steps = Array.from({ length: k }, (_, i) => i + 1)
      return cartesian(
        [
          lines([
            { name: 'α', x: [0, values.reps], y: [ALPHA, ALPHA], colour: tokens.muted, dash: 'dashed' },
            ...(k > 0
              ? ONE_D_TESTS.map((t, i) => ({
                  name: t,
                  x: steps,
                  y: shares[i],
                  colour: slotColour(tokens, i),
                  opacity: stale ? 0.4 : 1,
                }))
              : []),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'experiments', limits: [0, values.reps] },
          y: { label: 'share rejected at α = 0.05', limits: [0, 1] },
        },
      )
    },
    [k, shares, stale, values.reps, tokens],
  )
  const buildSamples = useCallback(
    (fig: Figure) =>
      cartesian(
        last
          ? [
              histogram(last.x, {
                bins: 15,
                range: [-4.5, 4.5],
                density: true,
                name: 'from N(0, 1)',
                colour: tokens.tab0,
                opacity: 0.35,
              }),
              histogram(last.y, {
                bins: 15,
                range: [-4.5, 4.5],
                density: true,
                name: 'from the alternative',
                colour: tokens.tab1,
                opacity: 0.35,
              }),
            ]
          : [],
        { figure: fig, x: { label: 'x', limits: [-4.5, 4.5] }, y: { label: 'density' } },
      ),
    [last, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={playback}
      title="Power, one experiment at a time"
      caption={`Each experiment draws a fresh sample of $n$ points from N(0, 1) and $n$ from the alternative and runs all six tests. Left: each test's share of rejections so far, which settles on its power; the dashed grey line is $\\alpha = 0.05$, the share every test should reach when $\\delta = 0$. Right: the two samples of the latest experiment. Play to run the experiments. A mean shift is found best by the $t$-test, Mann–Whitney and the energy test. A change of spread or shape leaves the $t$-test and Mann–Whitney near $\\alpha$ while the distribution tests climb, slowly for a change of shape; raise $n$ to see them separate.${
        stale ? ` (Running experiments: ${Math.round(100 * job.progress)}%.)` : ''
      }${job.phase === 'error' ? ` (The simulation failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <Choice
            label="how the second sample differs"
            value={values.kind}
            options={KINDS}
            onChange={(v) => set({ kind: v })}
            width="auto"
          />
          <NumberField
            label="strength δ (0: no difference)"
            value={values.delta}
            onChange={(v) => set({ delta: v })}
            min={0}
            max={1}
            step={0.01}
          />
          <NumberField
            label="points in each sample"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={10}
            max={80}
            step={1}
            integer
            ladder={[10, 40, 80]}
          />
          <NumberField
            label="experiments"
            value={values.reps}
            onChange={(v) => set({ reps: v })}
            min={20}
            max={200}
            step={1}
            integer
            ladder={[50, 100, 200]}
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
          />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `${f} of ${experiments.length} experiments`} />
          </div>
        </>
      }
      readouts={[
        { label: 'experiments', value: k },
        ...ONE_D_TESTS.map((t, i) => ({ label: t, value: k ? formatNumber(shares[i][k - 1]) : '—' })),
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <div className="md:col-span-2">
          <ResponsiveChart aspect={1.5} narrowAspect={1.3} build={buildShares} />
        </div>
        <ResponsiveChart aspect={0.75} narrowAspect={1.3} build={buildSamples} />
      </div>
    </FigureFrame>
  )
}
