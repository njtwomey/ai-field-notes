import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { randomisedMajorityBound, weightedMajority, weightedMajorityMistakeBound } from 'omai-engine/optim'
import { adversarialMajority, binaryExperts, traceExperts } from '../_shared/experts'
import { ruleColour } from '../_shared/figure'

type Scenario = 'independent' | 'adversary'

const SCENARIOS: { value: Scenario; label: string }[] = [
  { value: 'independent', label: 'independent experts' },
  { value: 'adversary', label: 'adversary, two experts' },
]

/** The worst expert's error rate in the independent scenario (a fair coin). */
const WORST = 0.5

/**
 * Mistakes of deterministic and randomised weighted majority against the best expert, with both mistake bounds
 * evaluated at the best expert's running mistake count.
 */
export function MistakeCount() {
  const tokens = useTokens()
  const { values, set } = useParams({
    scenario: 'independent' as Scenario,
    beta: 0.5,
    experts: 8,
    best: 0.1,
    rounds: 1000,
    seed: 1,
  })
  const { scenario, beta, best, rounds, seed } = values
  const n = scenario === 'adversary' ? 2 : values.experts

  const problem = useMemo(
    () => (scenario === 'adversary' ? adversarialMajority(rounds) : binaryExperts(seed, rounds, n, best, WORST)),
    [scenario, rounds, seed, n, best],
  )
  const vote = useMemo(() => traceExperts(weightedMajority({ beta }), problem), [beta, problem])
  const random = useMemo(() => traceExperts(weightedMajority({ beta, randomised: true }), problem), [beta, problem])

  const xs = useMemo(() => Array.from({ length: rounds }, (_, t) => t + 1), [rounds])
  const voteBound = useMemo(() => vote.bestLoss.map((m) => weightedMajorityMistakeBound(n, m, beta)), [vote, n, beta])
  const randomBound = useMemo(() => vote.bestLoss.map((m) => randomisedMajorityBound(n, m, beta)), [vote, n, beta])

  const range = useHeldRange(
    niceRange(padRange(extentOf([0, ...vote.learnerLoss, ...voteBound, ...randomBound]) ?? [0, 1], 0.04)),
    `${scenario}-${rounds}`,
  )

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'bound, weighted majority',
              x: xs,
              y: voteBound,
              colour: ruleColour(tokens, 'majority'),
              dash: 'dashed',
              width: 1.5,
            },
            {
              name: 'bound, randomised',
              x: xs,
              y: randomBound,
              colour: ruleColour(tokens, 'hedge'),
              dash: 'dashed',
              width: 1.5,
            },
            { name: 'best expert $m$', x: xs, y: vote.bestLoss, colour: tokens.fg, width: 2 },
            {
              name: 'weighted majority $M$',
              x: xs,
              y: vote.learnerLoss,
              colour: ruleColour(tokens, 'majority'),
              width: 2,
            },
            {
              name: 'randomised, expected $\\mathbb{E}[M]$',
              x: xs,
              y: random.learnerLoss,
              colour: ruleColour(tokens, 'hedge'),
              width: 2,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'round $t$', limits: [1, rounds] },
          y: { label: 'mistakes so far', limits: range },
        },
      ),
    [xs, voteBound, randomBound, vote, random, rounds, range, tokens],
  )

  const last = rounds - 1
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Weighted majority against the best expert"
      caption="Cumulative mistakes of weighted majority (the weighted vote), of randomised weighted majority (its expected mistakes, the sum of the weight on wrong experts), and of the best expert so far, with each algorithm's bound (dashed) evaluated at the best expert's count. Independent experts: fair-coin outcomes, and N experts wrong independently, the first at the chosen rate and the others at rates rising evenly to 0.5. Their errors rarely coincide, so the vote stays close to the best expert, can beat it with many experts ($N = 64$ at rate 0.2 and seed 1: 165 mistakes against 174), and both bounds are loose. Adversary: two experts always disagree and each outcome is set against the vote, so the vote errs every round while the better expert errs half the time; the randomised learner's expected mistakes approach the best expert's as $\beta \to 1$."
      controls={
        <>
          <Choice label="sequence" value={scenario} options={SCENARIOS} onChange={(v) => set({ scenario: v })} />
          <NumberField
            label="penalty $\beta$"
            value={beta}
            onChange={(v) => set({ beta: v })}
            min={0.01}
            max={0.99}
            step={0.01}
            ladder={[0.1, 0.5, 0.9]}
          />
          {scenario === 'independent' && (
            <>
              <NumberField
                label="experts $N$"
                value={values.experts}
                onChange={(v) => set({ experts: v })}
                min={2}
                max={128}
                step={1}
                integer
                ladder={[2, 8, 64]}
              />
              <NumberField
                label="best expert's error rate"
                value={best}
                onChange={(v) => set({ best: v })}
                min={0}
                max={0.5}
                step={0.01}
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
            </>
          )}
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
        </>
      }
      readouts={[
        { label: '$M$', value: formatNumber(vote.learnerLoss[last] ?? 0) },
        { label: '$\\mathbb{E}[M]$', value: formatNumber(random.learnerLoss[last] ?? 0) },
        { label: '$m$', value: formatNumber(vote.bestLoss[last] ?? 0) },
        { label: 'bound on $M$', value: formatNumber(voteBound[last] ?? 0) },
        { label: 'bound on $\\mathbb{E}[M]$', value: formatNumber(randomBound[last] ?? 0) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={350 / 280} narrowBelow={560} build={build} />
    </FigureFrame>
  )
}
