import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, SeedInput, useJob, useParams, useTokens } from 'omai-render/react'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../_shared/figure-hooks'
import type { ConditioningInput, ConditioningResult } from '../_shared/return-conditioning.stage'

const LIMITS: [number, number] = [-21, -3]
const RETURNS = Array.from({ length: 13 }, (_, i) => -20 + i)

/**
 * A return-conditioned policy asked for a range of target returns: the return it achieves against the target, beside
 * the returns in its training data.
 */
export function TargetReturn() {
  const t = useTokens()
  const { values, set } = useParams({ episodes: 200, steps: 1000, seed: 1 })
  const { episodes, steps, seed } = values
  const job = useJob<ConditioningResult>({
    inputs: [episodes, steps, seed],
    stages: [
      contentStage<undefined, ConditioningResult>({
        name: 'training the conditioned policy',
        module: 'model-based-and-offline/_shared/return-conditioning',
        fn: 'conditioningStudy',
        input: (): ConditioningInput => ({ episodes, steps, seed }),
      }),
    ],
  })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const counts = useMemo(
    () => RETURNS.map((g) => (result ? result.returns.filter((r) => r === g).length : 0)),
    [result],
  )
  const best = result ? Math.max(...result.returns) : Number.NaN

  const buildAchieved = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'achieved = target', x: LIMITS, y: LIMITS, colour: t.muted, dash: 'dashed', width: 1.5 },
            ...(result
              ? [{ name: 'achieved return', x: result.targets, y: result.achieved, colour: t.tab1, width: 2 }]
              : []),
          ]),
          ...(result ? [points([{ x: result.targets, y: result.achieved, colour: t.tab1, size: 6 }])] : []),
        ],
        {
          figure: fig,
          title: 'return achieved when asked for a target',
          x: { label: 'target return (start of the episode)', limits: LIMITS },
          y: { label: 'achieved return', limits: LIMITS },
        },
      ),
    [result, t],
  )

  const buildData = useCallback(
    (fig: Figure) =>
      cartesian(
        result
          ? [
              histogram(RETURNS, {
                bins: RETURNS.flatMap((g) => [g - 0.4, g + 0.4]),
                weights: counts,
                name: 'episodes',
                colour: t.tab0,
              }),
            ]
          : [],
        {
          figure: fig,
          title: 'returns in the training data',
          x: { label: 'episode return', limits: LIMITS },
          y: { label: 'episodes', limits: [0, Math.max(5, ...counts) * 1.1] },
        },
      ),
    [result, counts, t],
  )

  const status =
    job.phase === 'running'
      ? `training… ${Math.round(100 * job.progress)}%`
      : job.phase === 'error'
        ? `failed: ${String(job.error)}`
        : 'ready'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Asking a return-conditioned policy for a return"
      caption="An open room of 5 by 5 cells, start bottom left, goal top right, reward −1 per step and at most 20 steps, so the return is minus the number of steps and the best possible return is −8. Each training episode follows the optimal policy but takes a uniformly random action with its own probability $\varepsilon$, drawn uniformly from [0, 1]; the right panel shows the spread of returns this gives. The conditioned policy is RvS, the decision transformer's recipe without the transformer: a network with two hidden layers of 32 units reads the one-hot cell and the return-to-go divided by 20, and is trained by cross-entropy on the actions taken (omai behaviourCloning). It is then started with each target return and, after every step, its return-to-go is reduced by the reward received. Left: the return it achieves. Within the data's range the achieved return rises one for one with the target, usually a step or two better than asked, because the most common action in the data for a given cell and return-to-go is the one towards the goal. No target buys more than −8, the best return in the data and in the room."
      controls={
        <>
          <NumberField
            label="episodes in the data"
            value={episodes}
            onChange={(v) => set({ episodes: v })}
            min={20}
            max={1000}
            step={1}
            integer
            ladder={[50, 200, 500]}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={100}
            max={3000}
            step={1}
            integer
            ladder={[300, 1000, 2000]}
          />
          <SeedInput value={seed} onChange={(v) => set({ seed: v })} />
        </>
      }
      readouts={[
        { label: 'status', value: status },
        { label: 'best return in the data', value: Number.isFinite(best) ? String(best) : '…' },
        {
          label: 'targets met within 2 steps',
          value: result
            ? `${result.targets.filter((g, i) => Math.abs((result.achieved[i] ?? 0) - g) <= 2).length} of ${result.targets.length}`
            : '…',
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.1} build={buildAchieved} />
        <ResponsiveChart aspect={1.1} build={buildData} />
      </div>
    </FigureFrame>
  )
}
