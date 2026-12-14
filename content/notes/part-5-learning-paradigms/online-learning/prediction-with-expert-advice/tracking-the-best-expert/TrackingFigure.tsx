import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  useHeldRange,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fixedShare, followTheLeader, hedgeRule } from 'omai-engine/optim'
import { engineShareRate, SWITCH_SCHEDULE, switchingLosses, traceExperts } from '../_shared/experts'
import { expertColour, ruleColour } from '../_shared/figure'

const N = 4
const T = 1000
const ROUNDS = Array.from({ length: T }, (_, t) => t + 1)
const { losses: LOSSES, planted: PLANTED } = switchingLosses()
const PROBLEM = { losses: LOSSES }
const M_SWITCHES = SWITCH_SCHEDULE.length - 1
/** Player frames: five rounds a frame, frame f showing rounds 1 to 5(f + 1). */
const FRAMES = 200
const roundAt = (f: number) => Math.round(((f + 1) * T) / FRAMES)

/** The planted switching sequence's cumulative loss after each round: the comparator of the tracking regret. */
const COMPARATOR = (() => {
  const out: number[] = []
  let total = 0
  for (let t = 0; t < T; t++) {
    total += LOSSES[t]?.[PLANTED[t] ?? 0] ?? 0
    out.push(total)
  }
  return out
})()

/** Tracking regret after each round: the learner's cumulative loss minus the planted sequence's. */
const trackingRegret = (learnerLoss: readonly number[]): number[] => learnerLoss.map((v, t) => v - (COMPARATOR[t] ?? 0))

const FTL_REGRET = trackingRegret(traceExperts(followTheLeader(), PROBLEM).learnerLoss)

/** Fixed-share bound √(T P / 2) with P = (m+1) ln N + m ln(1/α) + (T−m−1) ln(1/(1−α)), at the tuned η. */
function fixedShareBound(alpha: number): number {
  const p =
    (M_SWITCHES + 1) * Math.log(N) + M_SWITCHES * Math.log(1 / alpha) + (T - M_SWITCHES - 1) * Math.log(1 / (1 - alpha))
  return Math.sqrt((T * p) / 2)
}

type Shown = 'share' | 'hedge'

const SHOWN: { value: Shown; label: string }[] = [
  { value: 'share', label: 'fixed share' },
  { value: 'hedge', label: 'Hedge' },
]

/** Cumulative regret against a switching best expert for FTL, Hedge and fixed share, with the weights over time. */
export function TrackingFigure() {
  const tokens = useTokens()
  const { values, set } = useParams({ eta: 0.3, alpha: M_SWITCHES / (T - 1), shown: 'share' as Shown })
  const { eta, alpha } = values
  const hedge = useMemo(() => {
    const run = traceExperts(hedgeRule(eta), PROBLEM)
    return { regret: trackingRegret(run.learnerLoss), weights: run.probabilities }
  }, [eta])
  const share = useMemo(() => {
    const run = traceExperts(fixedShare({ eta, alpha: engineShareRate(alpha, N) }), PROBLEM)
    return { regret: trackingRegret(run.learnerLoss), weights: run.probabilities }
  }, [eta, alpha])
  const playback = usePlayback(FRAMES, { fps: 60 })
  const { pause, seek } = playback
  // New learning or share rates give new runs, which open at the first rounds.
  useEffect(() => {
    pause()
    seek(0)
  }, [hedge, share, pause, seek])
  const t = roundAt(playback.frame)
  const xs = useMemo(() => ROUNDS.slice(0, t), [t])
  const run = values.shown === 'share' ? share : hedge

  const regret = useMemo(
    () => ({ ftl: FTL_REGRET.slice(0, t), hedge: hedge.regret.slice(0, t), share: share.regret.slice(0, t) }),
    [t, hedge, share],
  )
  const regretRange = useHeldRange(
    niceRange(padRange(extentOf([...regret.ftl, ...regret.hedge, ...regret.share]) ?? [0, 1], 0.04)),
  )

  const buildRegret = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'follow the leader', x: xs, y: regret.ftl, colour: ruleColour(tokens, 'ftl') },
            { name: 'Hedge', x: xs, y: regret.hedge, colour: ruleColour(tokens, 'hedge') },
            { name: 'fixed share', x: xs, y: regret.share, colour: ruleColour(tokens, 'share') },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'round $t$', limits: [0, T] },
          y: { label: 'regret vs switching sequence', limits: regretRange },
        },
      ),
    [xs, regret, regretRange, tokens],
  )
  const buildWeights = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            Array.from({ length: N }, (_, i) => ({
              name: `expert ${i + 1}`,
              x: xs,
              y: run.weights.slice(0, t).map((w) => w[i] ?? 0),
              colour: expertColour(tokens, i),
            })),
          ),
        ],
        { figure: fig, x: { label: 'round $t$', limits: [0, T] }, y: { label: 'weight', limits: [0, 1] } },
      ),
    [xs, run, t, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={playback}
      title="Tracking a best expert that switches"
      caption="Four experts with 0/1 losses. In each quarter of the 1000 rounds one expert errs with probability 0.2 and the others with 0.6; the good expert goes 1, 2, 3, then back to 1. Left: cumulative loss minus the loss of that switching sequence. Right: the weights of fixed share or Hedge, as chosen. Hedge's weight on a once-poor expert decays exponentially, so after each switch it needs longer to move; fixed share keeps every weight above $\alpha/N$ and moves after a few dozen rounds. Follow the leader waits until the new expert's total overtakes the old one's. Play to watch the regret curves and the weights unfold round by round; a larger $\alpha$ tracks faster but pays more on every stationary stretch."
      controls={
        <>
          <NumberField
            label="learning rate $\eta$"
            value={eta}
            onChange={(v) => set({ eta: v })}
            min={0.01}
            max={10}
            log
            ladder={[0.1, 0.3, 1]}
          />
          <NumberField
            label="share rate $\alpha$"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={1e-4}
            max={10 ** -0.5}
            log
          />
          <Choice label="weights of" value={values.shown} options={SHOWN} onChange={(v) => set({ shown: v })} />
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `round $t$ = ${roundAt(f)}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'FTL', value: formatNumber(FTL_REGRET[t - 1] ?? 0) },
        { label: 'Hedge', value: formatNumber(hedge.regret[t - 1] ?? 0) },
        { label: 'fixed share', value: formatNumber(share.regret[t - 1] ?? 0) },
        { label: 'fixed-share bound at $T$ (tuned $\\eta$)', value: formatNumber(fixedShareBound(alpha)) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-[3fr_2fr]">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 280}
          narrowAspect={350 / 280}
          narrowBelow={560}
          build={buildRegret}
        />
        <ResponsiveChart className="min-w-0" aspect={480 / 280} narrowAspect={350 / 280} build={buildWeights} />
      </div>
    </FigureFrame>
  )
}
