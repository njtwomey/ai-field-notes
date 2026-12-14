import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { learnerColour, regretChart, regretRange, roundsOf, useLastResult } from '../_shared/figure'
import type { BanditInput, BanditResult, BanditSweep } from './bandit.stage'

const REPEATS = 20
const SHOWN = 300

/**
 * One-point bandit gradient descent on quadratic losses (x - c_t)^2 over [-1, 1]: the centres and the points played in
 * the first rounds, the mean regret over repeated runs beside full-information gradient descent, and the regret after
 * T rounds against the exploration radius.
 */
export function OnePointBandit() {
  const t = useTokens()
  const { values, set } = useParams({ delta: 0.1, eta: 0.003, rounds: 2000, centre: 0.3, spread: 0.3, seed: 1 })
  const { delta, eta, rounds, centre, spread, seed } = values
  const studyStages = useMemo(
    () => [
      contentStage<undefined, BanditResult>({
        name: 'running',
        module: 'bandit-convex-optimisation/bandit',
        fn: 'banditStudy',
        input: (): BanditInput => ({ delta, eta, rounds, centre, spread, repeats: REPEATS, seed }),
      }),
    ],
    [delta, eta, rounds, centre, spread, seed],
  )
  const sweepStages = useMemo(
    () => [
      contentStage<undefined, BanditSweep>({
        name: 'sweeping δ',
        module: 'bandit-convex-optimisation/bandit',
        fn: 'banditSweep',
        input: (): BanditInput => ({ delta: 0, eta, rounds, centre, spread, repeats: REPEATS, seed }),
      }),
    ],
    [eta, rounds, centre, spread, seed],
  )
  const studyJob = useJob<BanditResult>({ stages: studyStages, inputs: [studyStages] })
  const sweepJob = useJob<BanditSweep>({ stages: sweepStages, inputs: [sweepStages] })
  const run = useLastResult<BanditResult | null>(studyJob.phase === 'done' ? studyJob.result : undefined, null)
  const sweep = useLastResult<BanditSweep | null>(sweepJob.phase === 'done' ? sweepJob.result : undefined, null)
  const opacity = studyJob.phase === 'running' ? 0.4 : 1

  const buildPlays = useCallback(
    (fig: Figure) => {
      const n = Math.min(SHOWN, run?.targets.length ?? 0)
      const ts = roundsOf(n)
      return cartesian(
        run
          ? [
              points([
                { name: 'targets $c_t$', x: ts, y: run.targets.slice(0, n), colour: t.muted, size: 3, opacity: 0.4 },
                {
                  name: 'played $y_t = x_t \\pm \\delta$',
                  x: ts,
                  y: run.plays.slice(0, n),
                  colour: learnerColour(t, 'bandit'),
                  size: 3,
                  opacity: 0.6 * opacity,
                },
              ]),
              lines([
                {
                  name: 'bandit centre $x_t$',
                  x: ts,
                  y: run.centres.slice(0, n),
                  colour: learnerColour(t, 'bandit'),
                  width: 2,
                  opacity,
                },
                {
                  name: 'full information',
                  x: ts,
                  y: run.fullPlays.slice(0, n),
                  colour: learnerColour(t, 'ogd'),
                  width: 1.5,
                  opacity,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'round t', limits: [1, SHOWN] },
          y: { label: 'point', limits: [-1.05, 1.05] },
        },
      )
    },
    [run, opacity, t],
  )

  const yLimits = useHeldRange(
    regretRange(run ? [run.banditRegret, run.fullRegret] : []),
    `${rounds}-${centre}-${spread}-${seed}`,
  )
  const buildRegret = useCallback(
    (fig: Figure) =>
      regretChart(
        fig,
        run
          ? [
              {
                name: `bandit, mean of ${REPEATS} runs`,
                regret: run.banditRegret,
                colour: learnerColour(t, 'bandit'),
                opacity,
              },
              { name: 'full information', regret: run.fullRegret, colour: learnerColour(t, 'ogd'), opacity },
            ]
          : [],
        { yLimits },
      ),
    [run, yLimits, opacity, t],
  )

  const buildSweep = useCallback(
    (fig: Figure) => {
      const y = niceRange(padRange(extentOf([0, ...(sweep ? sweep.regret : [])]) ?? [0, 1], 0.06))
      const op = sweepJob.phase === 'running' ? 0.4 : 1
      const current = run ? (run.banditRegret[run.banditRegret.length - 1] ?? 0) : 0
      return cartesian(
        sweep
          ? [
              lines([
                {
                  name: 'bandit regret after T rounds',
                  x: sweep.deltas,
                  y: sweep.regret,
                  colour: learnerColour(t, 'bandit'),
                  markers: true,
                  opacity: op,
                },
              ]),
              points([
                { name: 'current $\\delta$', x: [delta], y: [current], colour: t.fg, symbol: 'diamond', size: 12 },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'exploration radius $\\delta$', scale: 'log', limits: [0.01, 0.8] },
          y: { label: 'mean regret after $T$ rounds', limits: y },
        },
      )
    },
    [sweep, sweepJob.phase, run, delta, t],
  )

  const last = (xs: readonly number[] | undefined) => (xs && xs.length > 0 ? formatNumber(xs[xs.length - 1] ?? 0) : '…')

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Gradient descent from one loss value per round"
      caption="Quadratic losses $f_t(x) = (x - c_t)^2$ on $[-1, 1]$, with targets $c_t$ scattered around a centre (drag the horizontal line). The bandit learner keeps a centre $x_t$, plays $y_t = x_t + \delta u_t$ with $u_t = \pm 1$ at random, sees only $f_t(y_t)$, and steps on the one-point estimate $f_t(y_t) u_t / \delta$. Top left: the first 300 rounds; the played points (red) sit $\delta$ above or below the centre, and the full-information learner (blue) is shown for comparison. Top right: regret against the best fixed point, the bandit's averaged over 20 runs. Bottom: the bandit's regret after $T$ rounds against $\delta$, at the current $\eta$. A small $\delta$ makes the estimate's variance, of order $(f/\delta)^2$, swamp the step; a large $\delta$ pays the exploration cost $\delta^2$ in every round, because the played point is never the centre."
      controls={
        <>
          <NumberField
            label="exploration radius $\delta$"
            value={delta}
            onChange={(v) => set({ delta: v })}
            min={0.01}
            max={0.8}
            log
            ladder={[0.03, 0.1, 0.3]}
          />
          <NumberField
            label="step size $\eta$"
            value={eta}
            onChange={(v) => set({ eta: v })}
            min={0.0001}
            max={0.1}
            log
            ladder={[0.001, 0.003, 0.01]}
          />
          <NumberField
            label="rounds $T$"
            value={rounds}
            onChange={(v) => set({ rounds: v })}
            min={300}
            max={10000}
            step={100}
            integer
            ladder={[1000, 2000, 10000]}
          />
          <NumberField
            label="target centre"
            value={centre}
            onChange={(v) => set({ centre: v })}
            min={-0.8}
            max={0.8}
            step={0.05}
          />
          <NumberField
            label="target spread"
            value={spread}
            onChange={(v) => set({ spread: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} step={1} integer />
        </>
      }
      readouts={[
        { label: 'bandit regret (mean)', value: last(run?.banditRegret) },
        { label: 'full-information regret', value: last(run?.fullRegret) },
        { label: 'best fixed point', value: run ? formatNumber(run.comparator) : '…' },
        { label: 'T^(−1/4)', value: formatNumber(Math.pow(rounds, -0.25)) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 300}
          build={buildPlays}
          overlay={
            <DraggableLine
              colour={t.tab0}
              axis="y"
              value={centre}
              onChange={(v) => set({ centre: Math.round(Math.max(-0.8, Math.min(0.8, v)) * 20) / 20 })}
              min={-0.8}
              max={0.8}
              step={0.05}
              label="target centre"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 300} build={buildRegret} />
      </div>
      <ResponsiveChart className="mt-4" aspect={720 / 240} narrowAspect={360 / 260} build={buildSweep} />
    </FigureFrame>
  )
}
