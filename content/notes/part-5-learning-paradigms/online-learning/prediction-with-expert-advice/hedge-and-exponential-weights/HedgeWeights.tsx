import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  useHeldRange,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { hedgeRegretBound } from 'omai-engine/learn'
import { followTheLeader, hedgeRule } from 'omai-engine/optim'
import { alternatingLosses, bernoulliLosses, traceExp3, traceExperts } from '../_shared/experts'
import { expertColour, ruleColour } from '../_shared/figure'

type Sequence = 'gap' | 'coins' | 'alternating'

const SEQUENCES: { value: Sequence; label: string }[] = [
  { value: 'gap', label: 'one better expert' },
  { value: 'coins', label: 'fair coins' },
  { value: 'alternating', label: 'alternating' },
]

/** Loss probabilities of the four experts in the stochastic sequences. */
const MEANS: Record<'gap' | 'coins', number[]> = { gap: [0.35, 0.45, 0.5, 0.55], coins: [0.5, 0.5, 0.5, 0.5] }

/**
 * Hedge's weights over the experts and its regret, beside follow the leader and (optionally) Exp3 on the same losses,
 * with the bound ln N / eta + eta t / 8 at the chosen rate.
 */
export function HedgeWeights() {
  const tokens = useTokens()
  const { values, set } = useParams({
    sequence: 'gap' as Sequence,
    eta: 0.1,
    rounds: 1000,
    seed: 1,
    bandit: false as boolean,
  })
  const { sequence, eta, rounds, seed, bandit } = values

  const losses = useMemo(
    () => (sequence === 'alternating' ? alternatingLosses(rounds) : bernoulliLosses(seed, rounds, MEANS[sequence])),
    [sequence, rounds, seed],
  )
  const n = losses[0]?.length ?? 2
  const hedge = useMemo(() => traceExperts(hedgeRule(eta), { losses }), [eta, losses])
  const ftl = useMemo(() => traceExperts(followTheLeader(), { losses }), [losses])
  const exp3 = useMemo(() => (bandit ? traceExp3(losses, undefined, seed) : undefined), [bandit, losses, seed])

  const xs = useMemo(() => Array.from({ length: rounds }, (_, t) => t + 1), [rounds])
  const bound = useMemo(() => xs.map((t) => Math.log(n) / eta + (eta * t) / 8), [xs, n, eta])
  const tuned = Math.sqrt((8 * Math.log(n)) / rounds)

  const regretRange = useHeldRange(
    niceRange(
      padRange(extentOf([0, ...hedge.regret, ...ftl.regret, ...(exp3?.regret ?? []), ...bound]) ?? [0, 1], 0.04),
    ),
    `${sequence}-${rounds}`,
  )

  const buildRegret = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'bound $\\ln N/\\eta + \\eta t/8$',
              x: xs,
              y: bound,
              colour: tokens.muted,
              dash: 'dashed',
              width: 1.5,
            },
            { name: 'follow the leader', x: xs, y: ftl.regret, colour: ruleColour(tokens, 'ftl'), width: 2 },
            ...(exp3 === undefined
              ? []
              : [
                  {
                    name: 'Exp3 (bandit feedback)',
                    x: xs,
                    y: exp3.regret,
                    colour: ruleColour(tokens, 'exp3'),
                    width: 2,
                  },
                ]),
            { name: 'Hedge', x: xs, y: hedge.regret, colour: ruleColour(tokens, 'hedge'), width: 2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'round $t$', limits: [1, rounds] },
          y: { label: 'regret against the best expert so far', limits: regretRange },
        },
      ),
    [xs, bound, ftl, exp3, hedge, rounds, regretRange, tokens],
  )

  const buildWeights = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            Array.from({ length: n }, (_, i) => ({
              name: `expert ${i + 1}`,
              x: xs,
              y: hedge.probabilities.map((p) => p[i] ?? 0),
              colour: expertColour(tokens, i),
              width: 1.5,
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'round $t$', limits: [1, rounds] },
          y: { label: 'Hedge weight $p_{t,i}$', limits: [0, 1] },
        },
      ),
    [xs, n, hedge, rounds, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Hedge's weights and regret"
      caption="Left: cumulative loss minus the loss of the best single expert over the same rounds, for Hedge, follow the leader and, with bandit feedback on, Exp3; the dashed curve is Hedge's bound at the chosen $\eta$. Right: the distribution Hedge plays. With one better expert (loss rates 0.35, 0.45, 0.5, 0.55) the weight moves onto expert 1 and follow the leader does best of all. With fair coins every expert is as good as every other, and the best one in hindsight is ahead only by luck, which no learner can follow. On the alternating sequence (two experts, losses $(\frac{1}{2}, 0)$, then (0, 1) and (1, 0) in turn) the leader is always the expert about to lose, so follow the leader's regret grows as $t/2$ while Hedge stays near $\frac{1}{2}$ each. A larger $\eta$ reacts faster and pays more on noise; $\eta \to 0$ never learns."
      controls={
        <>
          <Choice label="losses" value={sequence} options={SEQUENCES} onChange={(v) => set({ sequence: v })} />
          <NumberField
            label="learning rate $\eta$"
            value={eta}
            onChange={(v) => set({ eta: v })}
            min={0.002}
            max={5}
            log
            ladder={[0.02, 0.1, 0.5, 2]}
          />
          <NumberField
            label="rounds $T$"
            value={rounds}
            onChange={(v) => set({ rounds: v })}
            min={20}
            max={5000}
            step={10}
            integer
            ladder={[100, 1000, 5000]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
          />
          <Toggle label="bandit feedback (Exp3)" value={bandit} onChange={(v) => set({ bandit: v })} />
        </>
      }
      readouts={[
        { label: 'Hedge regret', value: formatNumber(hedge.regret[rounds - 1] ?? 0) },
        { label: 'FTL regret', value: formatNumber(ftl.regret[rounds - 1] ?? 0) },
        ...(exp3 === undefined ? [] : [{ label: 'Exp3 regret', value: formatNumber(exp3.regret[rounds - 1] ?? 0) }]),
        { label: 'bound at $T$', value: formatNumber(hedgeRegretBound(rounds, n, eta)) },
        { label: 'tuned $\\eta = \\sqrt{8 \\ln N / T}$', value: formatNumber(tuned) },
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
