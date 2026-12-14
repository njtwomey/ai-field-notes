import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  SeedInput,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { jobStatus, useLastResult } from '../_shared/figure-hooks'
import type { FqiInput, FqiRegressor, FqiResult } from '../_shared/fitted-q.stage'

const LABELS: Record<FqiRegressor, string> = {
  'extra-trees': 'extra trees',
  tree: 'one regression tree',
  linear: 'linear per action',
}
/** Greedy episodes per evaluation: few enough for the speed budget, the same start states for every curve. */
const EVAL_EPISODES = 5
/** The time limit of CartPole-v1. */
const MAX_RETURN = 500

/**
 * Fitted Q-iteration on a batch of random cart-pole play, with extra trees, a single regression tree and a linear model
 * as the regressor: the return of each iterate's greedy policy on the real task, and the fitted value of the logged
 * start states against the k-step bound, computed in the stage worker. A draggable iteration sets the readouts.
 */
export function FittedQCartPole() {
  const t = useTokens()
  const { values, set } = useParams({
    episodes: 100,
    iterations: 25,
    gamma: 0.95,
    trees: 6,
    minLeaf: 5,
    seed: 1,
    k: 25,
  })
  const { episodes, iterations, gamma, trees, minLeaf, seed, k } = values
  const job = useJob<FqiResult>({
    inputs: [episodes, iterations, gamma, trees, minLeaf, seed],
    stages: [
      contentStage<undefined, FqiResult>({
        name: 'fitted Q-iteration on cart-pole',
        module: 'value-based-methods/_shared/fitted-q',
        fn: 'cartPoleFqi',
        input: (): FqiInput => ({ episodes, iterations, gamma, trees, minLeaf, evalEpisodes: EVAL_EPISODES, seed }),
      }),
    ],
  })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const K = result?.input.iterations ?? iterations
  const g = result?.input.gamma ?? gamma
  const axis = useMemo(() => Array.from({ length: K }, (_, i) => i + 1), [K])
  const bound = useMemo(() => axis.map((n) => (1 - g ** n) / (1 - g)), [axis, g])
  const colourOf = useCallback(
    (r: FqiRegressor) => (r === 'extra-trees' ? t.tab0 : r === 'tree' ? t.tab1 : t.tab2),
    [t],
  )
  const at = Math.min(K, Math.max(1, Math.round(k)))

  const buildReturn = useCallback(
    (fig: Figure) =>
      cartesian(
        result
          ? [
              lines([
                {
                  name: `random behaviour (${formatNumber(result.behaviourReturn)})`,
                  x: [1, K],
                  y: [result.behaviourReturn, result.behaviourReturn],
                  colour: t.muted,
                  dash: 'dashed',
                  width: 1.5,
                },
                ...result.curves.map((c) => ({
                  name: LABELS[c.regressor],
                  x: axis,
                  y: c.greedyReturn,
                  colour: colourOf(c.regressor),
                  width: 2,
                })),
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'return of the greedy policy of $Q_k$',
          x: { label: 'iteration $k$', limits: [1, Math.max(2, K)] },
          y: { label: 'steps balanced (mean return)', limits: [0, MAX_RETURN] },
        },
      ),
    [result, axis, K, colourOf, t],
  )

  const buildValue = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: '$k$-step bound $(1 - \\gamma^k)/(1 - \\gamma)$',
              x: axis,
              y: bound,
              colour: t.muted,
              dash: 'dashed',
              width: 1.5,
            },
            ...(result
              ? result.curves.map((c) => ({
                  name: LABELS[c.regressor],
                  x: axis,
                  y: c.startValue,
                  colour: colourOf(c.regressor),
                  width: 2,
                }))
              : []),
          ]),
        ],
        {
          figure: fig,
          title: 'fitted value $\\max_a Q_k(s_0, a)$ of the start states',
          x: { label: 'iteration $k$', limits: [1, Math.max(2, K)] },
          y: { label: 'discounted return', limits: [0, 1 / (1 - g)] },
        },
      ),
    [result, axis, bound, g, colourOf, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Fitted Q-iteration on a batch of random cart-pole play"
      caption={`A uniformly random policy plays the given number of CartPole-v1 episodes; the batch is the transitions it logs, about 20 to 25 per episode, with reward 1 per step and termination when the pole falls past 12° or the cart leaves the track. Fitted Q-iteration then never touches the environment again: iteration $k$ regresses $r + \\gamma \\max_{a'} Q_{k-1}(s', a')$ on the logged state-action pairs, starting from $Q_0 = 0$. The three regressors are an ensemble of extremely randomised trees on the four state variables and the action, a single regression tree on the same inputs, and a ridge-regularised linear model with a separate weight vector per action. Left: after each iteration the greedy policy of $Q_k$ runs on the real task for ${EVAL_EPISODES} episodes with the same start states (the time limit is 500 steps). Right: the mean of $\\max_a Q_k(s_0, a)$ over the logged start states, against $(1 - \\gamma^k)/(1 - \\gamma)$, the value of surviving $k$ more steps and the largest value a $k$-step value can take. The trees' values track the bound because $Q_k$ is a $k$-step value. The value of a cart-pole state falls off on both sides of upright, which a linear function cannot represent, so the linear model's greedy policy pushes one way and fails faster than random play. Drag the vertical line to read the curves at another iteration. Training runs in the background; the last result stays on screen.`}
      controls={
        <>
          <NumberField
            label="random episodes in the batch"
            value={episodes}
            onChange={(v) => set({ episodes: v })}
            min={10}
            max={400}
            step={10}
            integer
            ladder={[25, 100, 200]}
          />
          <NumberField
            label="iterations $K$"
            value={iterations}
            onChange={(v) => set({ iterations: v, k: v })}
            min={2}
            max={60}
            step={1}
            integer
            ladder={[10, 25, 40]}
          />
          <NumberField
            label="discount $\gamma$"
            value={gamma}
            onChange={(v) => set({ gamma: v })}
            min={0.8}
            max={0.99}
            step={0.01}
            ladder={[0.9, 0.95, 0.98]}
          />
          <NumberField
            label="trees in the ensemble"
            value={trees}
            onChange={(v) => set({ trees: v })}
            min={1}
            max={30}
            step={1}
            integer
            ladder={[3, 6, 15]}
          />
          <NumberField
            label="smallest leaf"
            value={minLeaf}
            onChange={(v) => set({ minLeaf: v })}
            min={1}
            max={50}
            step={1}
            integer
            ladder={[2, 5, 20]}
          />
          <SeedInput value={seed} onChange={(v) => set({ seed: v })} />
        </>
      }
      readouts={[
        { label: 'status', value: jobStatus(job) },
        {
          label: 'transitions in the batch, mean random return',
          value: result ? `${result.transitions}, ${formatNumber(result.behaviourReturn)}` : '…',
        },
        ...(result?.curves ?? []).map((c) => ({
          label: `${LABELS[c.regressor]} at $k = ${at}$: greedy return, start value`,
          value: `${formatNumber(c.greedyReturn[at - 1] ?? 0)}, ${formatNumber(c.startValue[at - 1] ?? 0)}`,
        })),
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 280}
          build={buildReturn}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={at}
              onChange={(x) => set({ k: Math.min(K, Math.max(1, Math.round(x))) })}
              min={1}
              max={K}
              step={1}
              label="iteration for the readouts"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildValue} />
      </div>
    </FigureFrame>
  )
}
