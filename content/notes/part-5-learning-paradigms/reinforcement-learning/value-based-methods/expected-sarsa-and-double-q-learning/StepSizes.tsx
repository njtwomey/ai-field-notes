import { useCallback } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, SeedInput, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { jobStatus, useLastResult } from '../_shared/figure-hooks'
import type { StepSizeInput, StepSizeMethod, StepSizeResult } from '../_shared/step-size.stage'

const ALPHAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]

const LABELS: Record<StepSizeMethod, string> = {
  sarsa: 'SARSA',
  'expected-sarsa': 'expected SARSA',
  'q-learning': 'Q-learning',
}

/**
 * Interim performance on cliff walking against the step size (Sutton and Barto, Figure 6.3): SARSA, expected SARSA and
 * Q-learning, mean reward per episode over the first episodes of learning, averaged over runs in the stage worker.
 */
export function StepSizes() {
  const t = useTokens()
  const { values, set } = useParams({ episodes: 100, runs: 4, epsilon: 0.1, seed: 1 })
  const { episodes, runs, epsilon, seed } = values
  const job = useJob<StepSizeResult>({
    inputs: [episodes, runs, epsilon, seed],
    stages: [
      contentStage<undefined, StepSizeResult>({
        name: 'training at ten step sizes',
        module: 'value-based-methods/_shared/step-size',
        fn: 'stepSizeStudy',
        input: (): StepSizeInput => ({ alphas: ALPHAS, episodes, runs, epsilon, seed }),
      }),
    ],
  })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const colourOf = useCallback(
    (m: StepSizeMethod) => (m === 'q-learning' ? t.tab0 : m === 'sarsa' ? t.tab1 : t.tab2),
    [t],
  )

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        result
          ? [
              lines(
                result.curves.map((c) => ({
                  name: LABELS[c.method],
                  x: ALPHAS,
                  y: c.reward,
                  colour: colourOf(c.method),
                  width: 2,
                  markers: true,
                })),
              ),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'step size $\\alpha$', limits: [0.05, 1.05] },
          y: { label: 'mean reward per episode' },
        },
      ),
    [result, colourOf],
  )

  const best = (m: StepSizeMethod) => {
    const c = result?.curves.find((x) => x.method === m)
    if (!c) return '…'
    const i = c.reward.indexOf(Math.max(...c.reward))
    return `${formatNumber(c.reward[i] ?? Number.NaN)} at α = ${ALPHAS[i]}`
  }

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Cliff walking: reward while learning against the step size"
      caption={`Cliff walking (every step pays −1, a step into the cliff pays −100 and returns the agent to the start), learned with $\\varepsilon$-greedy behaviour and $\\gamma = 1$ for the given number of episodes at each step size $\\alpha$. Each point is the mean reward per episode over those episodes, averaged over the runs, which measures how well the agent does while it learns. SARSA's target depends on the next action it samples, so a large $\\alpha$ lets single exploratory steps move its values a long way, and its curve flattens or falls. Expected SARSA's target averages over the next action and has no such sampling noise; on this deterministic task it keeps improving up to $\\alpha = 1$. Q-learning learns the risky edge path and keeps paying for exploratory falls. Runs are computed in the background; the last result stays on screen.`}
      controls={
        <>
          <NumberField
            label="episodes per run"
            value={episodes}
            onChange={(v) => set({ episodes: v })}
            min={20}
            max={500}
            step={10}
            integer
            ladder={[50, 100, 200]}
          />
          <NumberField
            label="runs averaged"
            value={runs}
            onChange={(v) => set({ runs: v })}
            min={1}
            max={50}
            step={1}
            integer
            ladder={[2, 4, 10]}
          />
          <NumberField
            label="exploration $\varepsilon$"
            value={epsilon}
            onChange={(v) => set({ epsilon: v })}
            min={0.01}
            max={0.3}
            step={0.01}
            ladder={[0.05, 0.1, 0.2]}
          />
          <SeedInput value={seed} onChange={(v) => set({ seed: v })} />
        </>
      }
      readouts={[
        { label: 'status', value: jobStatus(job) },
        { label: 'best SARSA', value: best('sarsa') },
        { label: 'best expected SARSA', value: best('expected-sarsa') },
        { label: 'best Q-learning', value: best('q-learning') },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
