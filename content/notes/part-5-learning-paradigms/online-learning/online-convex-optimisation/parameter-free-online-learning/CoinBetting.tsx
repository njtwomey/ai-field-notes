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
import { learnerColour, roundsOf, useLastResult } from '../_shared/figure'
import type { CoinInput, CoinResult, CoinSweep } from './coin.stage'

/** Regret is drawn on a log axis; values below 1 sit at 1. */
const floor1 = (v: number) => Math.max(1, v)

/**
 * The Krichevsky–Trofimov coin bettor against online gradient descent with a constant step on absolute losses
 * |w - z_t| on the real line: plays over the rounds with the targets, and the final regret of gradient descent over a
 * grid of step sizes beside the bettor's, which has no step size.
 */
export function CoinBetting() {
  const t = useTokens()
  const { values, set } = useParams({ eta: 0.1, target: 3, spread: 1, rounds: 1000, initialWealth: 1, seed: 1 })
  const { eta, target, spread, rounds, initialWealth, seed } = values
  const input = useMemo(
    (): CoinInput => ({ eta, target, spread, rounds, initialWealth, seed }),
    [eta, target, spread, rounds, initialWealth, seed],
  )
  const studyStages = useMemo(
    () => [
      contentStage<undefined, CoinResult>({
        name: 'running',
        module: 'parameter-free-online-learning/coin',
        fn: 'coinStudy',
        input: () => input,
      }),
    ],
    [input],
  )
  const sweepStages = useMemo(
    () => [
      contentStage<undefined, CoinSweep>({
        name: 'sweeping step sizes',
        module: 'parameter-free-online-learning/coin',
        fn: 'coinSweep',
        input: (): CoinInput => ({ eta: 0, target, spread, rounds, initialWealth, seed }),
      }),
    ],
    [target, spread, rounds, initialWealth, seed],
  )
  const studyJob = useJob<CoinResult>({ stages: studyStages, inputs: [studyStages] })
  const sweepJob = useJob<CoinSweep>({ stages: sweepStages, inputs: [sweepStages] })
  const run = useLastResult<CoinResult | null>(studyJob.phase === 'done' ? studyJob.result : undefined, null)
  const sweep = useLastResult<CoinSweep | null>(sweepJob.phase === 'done' ? sweepJob.result : undefined, null)
  const opacity = studyJob.phase === 'running' ? 0.4 : 1

  const fit = niceRange(
    padRange(
      extentOf([0, target - 3 * spread, target + 3 * spread, ...(run ? [...run.coinPlays, ...run.ogdPlays] : [])]) ?? [
        0, 1,
      ],
      0.05,
    ),
  )
  const yPlays = useHeldRange(fit, `${rounds}-${seed}-${Math.round(target)}`)

  const buildPlays = useCallback(
    (fig: Figure) => {
      const ts = roundsOf(run?.targets.length ?? 0)
      return cartesian(
        run
          ? [
              points([{ name: 'targets $z_t$', x: ts, y: run.targets, colour: t.muted, size: 3, opacity: 0.35 }]),
              lines([
                {
                  name: 'gradient descent, constant $\\eta$',
                  x: ts,
                  y: run.ogdPlays,
                  colour: learnerColour(t, 'ogd'),
                  width: 1.5,
                  opacity,
                },
                {
                  name: 'KT coin bettor',
                  x: ts,
                  y: run.coinPlays,
                  colour: learnerColour(t, 'coin'),
                  width: 1.5,
                  opacity,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'round $t$', limits: [1, Math.max(2, rounds)] },
          y: { label: 'play $w_t$', limits: yPlays },
        },
      )
    },
    [run, yPlays, rounds, opacity, t],
  )

  const buildSweep = useCallback(
    (fig: Figure) => {
      const all = sweep ? [...sweep.ogd, sweep.coin, sweep.bound].map(floor1) : [1, 10]
      const lo = Math.min(...all)
      const hi = Math.max(...all)
      const op = sweepJob.phase === 'running' ? 0.4 : 1
      const current = run ? floor1(run.ogdRegret[run.ogdRegret.length - 1] ?? 1) : 1
      return cartesian(
        sweep
          ? [
              lines([
                {
                  name: 'gradient descent',
                  x: sweep.etas,
                  y: sweep.ogd.map(floor1),
                  colour: learnerColour(t, 'ogd'),
                  markers: true,
                  opacity: op,
                },
                {
                  name: 'KT coin bettor (no step size)',
                  x: [1e-3, 1e2],
                  y: [floor1(sweep.coin), floor1(sweep.coin)],
                  colour: learnerColour(t, 'coin'),
                  opacity: op,
                },
                {
                  name: 'KT guarantee',
                  x: [1e-3, 1e2],
                  y: [floor1(sweep.bound), floor1(sweep.bound)],
                  colour: learnerColour(t, 'coin'),
                  dash: 'dashed',
                  width: 1.5,
                  opacity: op,
                },
              ]),
              points([{ name: 'current $\\eta$', x: [eta], y: [current], colour: t.fg, symbol: 'diamond', size: 12 }]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'gradient-descent step size $\\eta$', scale: 'log', limits: [1e-3, 1e2] },
          y: { label: 'regret after T rounds', scale: 'log', limits: [Math.max(1, lo / 2), hi * 2] },
        },
      )
    },
    [sweep, sweepJob.phase, run, eta, t],
  )

  const last = (xs: readonly number[] | undefined) => (xs && xs.length > 0 ? formatNumber(xs[xs.length - 1] ?? 0) : '…')

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Betting on the negative gradient"
      caption="Absolute losses $f_t(w) = |w - z_t|$ on the whole real line, with targets $z_t$ scattered around a centre (drag the horizontal line, or type it). The gradients are $\pm 1$, so $G = 1$, but no diameter $D$ bounds the comparator. Left: plays of gradient descent with a constant step $\eta$ from $w = 0$ (blue), and of the Krichevsky–Trofimov coin bettor (purple), which bets a fraction of its wealth equal to the average past negative gradient. Right: the regret of gradient descent after $T$ rounds for 21 step sizes (the diamond is the current $\eta$), against the bettor's regret, which has no step size to choose, and its guarantee (dashed). Move the centre from 0.3 to 30: the best step size moves by a factor of 100, and the bettor stays within a small factor of the best one at every scale."
      controls={
        <>
          <NumberField
            label="target centre"
            value={target}
            onChange={(v) => set({ target: v })}
            min={-50}
            max={50}
            step={0.1}
          />
          <NumberField
            label="gradient-descent $\eta$"
            value={eta}
            onChange={(v) => set({ eta: v })}
            min={0.001}
            max={100}
            log
            ladder={[0.01, 0.1, 1, 10]}
          />
          <NumberField
            label="target spread"
            value={spread}
            onChange={(v) => set({ spread: v })}
            min={0}
            max={5}
            step={0.1}
          />
          <NumberField
            label="rounds $T$"
            value={rounds}
            onChange={(v) => set({ rounds: v })}
            min={50}
            max={5000}
            step={50}
            integer
            ladder={[200, 1000, 5000]}
          />
          <NumberField
            label="initial wealth $\varepsilon$"
            value={initialWealth}
            onChange={(v) => set({ initialWealth: v })}
            min={0.01}
            max={100}
            log
            ladder={[0.1, 1, 10]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} step={1} integer />
        </>
      }
      readouts={[
        { label: 'comparator u (median of z)', value: run ? formatNumber(run.comparator) : '…' },
        { label: 'regret, gradient descent', value: last(run?.ogdRegret) },
        { label: 'regret, coin bettor', value: last(run?.coinRegret) },
        {
          label: 'oracle-tuned rate $|u| G \\sqrt{T}$',
          value: run ? formatNumber(Math.abs(run.comparator) * Math.sqrt(rounds)) : '…',
        },
        { label: 'KT guarantee', value: sweep ? formatNumber(sweep.bound) : '…' },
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
              value={target}
              onChange={(v) => set({ target: Math.round(v * 10) / 10 })}
              min={-50}
              max={50}
              step={0.1}
              label="target centre"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 300} build={buildSweep} />
      </div>
    </FigureFrame>
  )
}
