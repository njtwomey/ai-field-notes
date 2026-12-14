import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, SeedInput, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { jobStatus, useLastResult } from '../_shared/figure-hooks'
import type { BiasInput, BiasMethod, BiasResult } from '../_shared/maximisation-bias.stage'

const LABELS: Record<BiasMethod, string> = {
  'q-learning': 'Q-learning',
  'double-q-learning': 'double Q-learning',
  'expected-sarsa': 'expected SARSA',
}

const mean = (xs: readonly number[]) => (xs.length === 0 ? Number.NaN : xs.reduce((a, b) => a + b, 0) / xs.length)

/**
 * Q-learning, double Q-learning and expected SARSA on the maximisation-bias MDP of Sutton and Barto (Example 6.7): the
 * share of episodes that start with the bad action left, per episode, averaged over runs in the stage worker.
 */
export function MaximisationBias() {
  const t = useTokens()
  const { values, set } = useParams({ branches: 10, episodes: 300, runs: 200, alpha: 0.1, epsilon: 0.1, seed: 1 })
  const { branches, episodes, runs, alpha, epsilon, seed } = values
  const job = useJob<BiasResult>({
    inputs: [branches, episodes, runs, alpha, epsilon, seed],
    stages: [
      contentStage<undefined, BiasResult>({
        name: 'training three agents',
        module: 'value-based-methods/_shared/maximisation-bias',
        fn: 'maximisationBiasStudy',
        input: (): BiasInput => ({ branches, episodes, runs, alpha, epsilon, seed }),
      }),
    ],
  })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const shown = result?.input.episodes ?? episodes
  const axis = useMemo(() => Array.from({ length: shown }, (_, e) => e + 1), [shown])
  const colourOf = useCallback(
    (m: BiasMethod) => (m === 'q-learning' ? t.tab0 : m === 'double-q-learning' ? t.tab3 : t.tab2),
    [t],
  )
  const optimal = 50 * (result?.input.epsilon ?? epsilon)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: `optimal under $\\varepsilon$-greedy (${formatNumber(optimal)}%)`,
              x: [1, shown],
              y: [optimal, optimal],
              colour: t.muted,
              dash: 'dashed',
              width: 1.5,
            },
            ...(result
              ? result.curves.map((c) => ({
                  name: LABELS[c.method],
                  x: axis,
                  y: c.left.map((v) => 100 * v),
                  colour: colourOf(c.method),
                  width: 2,
                }))
              : []),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'episode', limits: [1, shown] },
          y: { label: '% of runs that go left from A', limits: [0, 100] },
        },
      ),
    [result, axis, shown, optimal, colourOf, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Maximisation bias: Q-learning against double Q-learning"
      caption={`The MDP of Sutton and Barto (Example 6.7). Every episode starts in state A. Right ends the episode with reward 0. Left moves to state B with reward 0, and each of B's actions ends the episode with a reward drawn from a normal distribution with mean −0.1 and standard deviation 1, so left is worth −0.1 and right is the better action. All three agents act $\\varepsilon$-greedily with step size $\\alpha$ and $\\gamma = 1$. The curves show the percentage of runs that go left in each episode. A greedy agent that knew the values would go left only when exploration picks left, $\\varepsilon/2$ of the time (dashed). Q-learning backs up the maximum of B's noisy estimates, which is above −0.1, so for many episodes it prefers left. Expected SARSA backs up a value dominated by the same maximum and behaves similarly. Double Q-learning chooses B's best action with one table and evaluates it with the other, and quickly settles near the dashed line. More actions at B make the maximum of the noise larger and the bias stronger. Runs are computed in the background; the last result stays on screen.`}
      controls={
        <>
          <NumberField
            label="actions at B"
            value={branches}
            onChange={(v) => set({ branches: v })}
            min={2}
            max={50}
            step={1}
            integer
            ladder={[2, 10, 30]}
          />
          <NumberField
            label="episodes"
            value={episodes}
            onChange={(v) => set({ episodes: v })}
            min={20}
            max={1000}
            step={10}
            integer
            ladder={[100, 300, 1000]}
          />
          <NumberField
            label="runs averaged"
            value={runs}
            onChange={(v) => set({ runs: v })}
            min={10}
            max={1000}
            step={10}
            integer
            ladder={[50, 200, 500]}
          />
          <NumberField
            label="step size $\alpha$"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.01}
            max={1}
            step={0.01}
            ladder={[0.05, 0.1, 0.3]}
          />
          <NumberField
            label="exploration $\varepsilon$"
            value={epsilon}
            onChange={(v) => set({ epsilon: v })}
            min={0}
            max={0.5}
            step={0.01}
            ladder={[0.05, 0.1, 0.2]}
          />
          <SeedInput value={seed} onChange={(v) => set({ seed: v })} />
        </>
      }
      readouts={[
        { label: 'status', value: jobStatus(job) },
        ...(result?.curves ?? []).map((c) => ({
          label: `${LABELS[c.method]}: % left over the last 50 episodes, learnt Q(A, left)`,
          value: `${formatNumber(100 * mean(c.left.slice(-50)))}%, ${formatNumber(c.valueLeft)}`,
        })),
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
