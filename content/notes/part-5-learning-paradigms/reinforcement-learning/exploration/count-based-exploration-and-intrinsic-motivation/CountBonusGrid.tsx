import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { learnerColour, useLastResult } from '../_shared/figure'
import {
  GAMMA,
  GOAL,
  GRID_H,
  GRID_W,
  type GridInput,
  type GridLearner,
  type GridStudy,
  MAX_STEPS,
  START,
} from '../_shared/grid-study'

const TITLES: Record<GridLearner, string> = {
  'epsilon-greedy': '$\\varepsilon$-greedy Q-learning',
  'count-bonus': 'Q-learning + count bonus',
}
/** Episodes averaged in the moving share of runs that reach the goal. */
const WINDOW = 10

/** log10(1 + visits) per cell as heatmap rows, bottom row first (grid row 0 is the top). */
function logVisits(visits: readonly number[]): number[][] {
  return Array.from({ length: GRID_H }, (_, y) =>
    Array.from({ length: GRID_W }, (_, x) => Math.log10(1 + visits[(GRID_H - 1 - y) * GRID_W + x])),
  )
}

const cellXY = (cell: number): [number, number] => [cell % GRID_W, GRID_H - 1 - Math.floor(cell / GRID_W)]

function movingMean(values: readonly number[], window: number): number[] {
  return values.map((_, i) => {
    const from = Math.max(0, i - window + 1)
    let sum = 0
    for (let j = from; j <= i; j++) sum += values[j]
    return sum / (i - from + 1)
  })
}

/**
 * ε-greedy Q-learning against Q-learning with a count bonus on an open grid with a distant goal
 * (`../_shared/grid-study`, in the stage worker): visits per cell over the whole run, and the share of runs that reach
 * the goal in each episode.
 */
export function CountBonusGrid() {
  const t = useTokens()
  const { values, set } = useParams({
    beta: 0.02,
    epsilon: 0.1,
    optimisticStart: true as boolean,
    episodes: 150,
    repeats: 5,
    seed: 1,
  })
  const { beta, epsilon, optimisticStart, episodes, repeats, seed } = values
  const stages = useMemo(
    () => [
      contentStage<undefined, GridStudy>({
        name: 'training',
        module: 'exploration/_shared/count-grid',
        fn: 'gridStudy',
        input: (): GridInput => ({ beta, optimisticStart, epsilon, episodes, repeats, seed }),
      }),
    ],
    [beta, optimisticStart, epsilon, episodes, repeats, seed],
  )
  const job = useJob<GridStudy>({ stages, inputs: [stages] })
  const study = useLastResult(job.phase === 'done' ? job.result : undefined)
  const running = job.phase === 'running'

  const peak = useMemo(() => {
    if (!study) return 1
    return Math.max(1, ...Object.values(study).flatMap((r) => r.visits.map((v) => Math.log10(1 + v))))
  }, [study])

  const buildGrid = useCallback(
    (learner: GridLearner) => (fig: Figure) => {
      const axes = {
        figure: fig,
        title: TITLES[learner],
        aspect: 'equal' as const,
        x: { limits: [-0.5, GRID_W - 0.5] as [number, number], show: false, splitLine: false },
        y: { limits: [-0.5, GRID_H - 0.5] as [number, number], show: false, splitLine: false },
      }
      const r = study?.[learner]
      const [sx, sy] = cellXY(START)
      const [gx, gy] = cellXY(GOAL)
      const marks = points([
        {
          name: 'start and goal',
          x: [sx, gx],
          y: [sy, gy],
          labels: ['S', 'G'],
          labelPosition: 'inside',
          labelColour: t.fg,
          labelWeight: 'bold',
          symbol: 'none',
        },
      ])
      if (!r) return cartesian([marks], axes)
      return cartesian(
        [
          heatmap(logVisits(r.visits), {
            x: Array.from({ length: GRID_W }, (_, i) => i),
            y: Array.from({ length: GRID_H }, (_, i) => i),
            smooth: 'cells',
            ramp: palette.sequential,
            range: [0, peak],
            label: '$\\log_{10}(1 + \\text{visits})$',
          }),
          marks,
        ],
        axes,
      )
    },
    [study, peak, t],
  )
  const buildEpsilon = useMemo(() => buildGrid('epsilon-greedy'), [buildGrid])
  const buildBonus = useMemo(() => buildGrid('count-bonus'), [buildGrid])

  const buildReach = useCallback(
    (fig: Figure) => {
      const axes = {
        figure: fig,
        x: { label: 'episode', limits: [1, Math.max(2, episodes)] as [number, number] },
        y: { label: `runs reaching G (mean of ${WINDOW} episodes)`, limits: [0, 1] as [number, number] },
      }
      if (!study) return cartesian([], axes)
      return cartesian(
        [
          lines(
            (['epsilon-greedy', 'count-bonus'] as GridLearner[]).map((learner) => {
              const y = movingMean(study[learner].reached, WINDOW)
              return {
                name: TITLES[learner],
                x: y.map((_, i) => i + 1),
                y,
                colour: learnerColour(t, learner),
                width: 2,
              }
            }),
          ),
        ],
        axes,
      )
    },
    [study, episodes, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A count bonus on a grid with a distant goal"
      caption={`A ${GRID_W} × ${GRID_H} grid; the agent starts at S, moves deterministically, and earns 1 for entering G, which ends the episode. Every other step earns 0, and an episode stops after ${MAX_STEPS} steps. Both learners are Q-learning with step size 0.5, $\\gamma = ${GAMMA}$ and $\\varepsilon$-greedy actions. The bonus learner also earns $\\beta/\\sqrt{N(s')}$ for entering a cell it has entered $N(s')$ times. Top: visits per cell over the whole run (log scale, mean of ${repeats} runs). Bottom: the share of runs that reach G, averaged over ${WINDOW} episodes. $\\varepsilon$-greedy wanders near S and finds G late, if at all; the bonus learner sweeps the grid in its first few episodes. Before G is found the bonus is the only reward, so $\\beta$ only rescales the values and the paths do not depend on it. After G is found, a small $\\beta$ lets the agent settle on the shortest route; with $\\beta = 0.1$ the bonus outweighs the goal and the agent keeps touring the grid. Turn off the optimistic start to see the bonus fail: untried actions keep the value 0 while tried ones carry positive bonuses, so the agent repeats itself.`}
      controls={
        <>
          <NumberField
            label="bonus $\beta$"
            value={beta}
            onChange={(v) => set({ beta: v })}
            min={0}
            max={1}
            step={0.005}
            ladder={[0.01, 0.02, 0.1, 0.3]}
          />
          <NumberField
            label="$\varepsilon$"
            value={epsilon}
            onChange={(v) => set({ epsilon: v })}
            min={0}
            max={1}
            step={0.01}
            ladder={[0, 0.1, 0.3]}
          />
          <Toggle
            label="optimistic start $\beta/(1 - \gamma)$"
            value={optimisticStart}
            onChange={(v) => set({ optimisticStart: v })}
          />
          <NumberField
            label="episodes"
            value={episodes}
            onChange={(v) => set({ episodes: v })}
            min={10}
            max={600}
            step={10}
            integer
            ladder={[50, 150, 400]}
          />
          <NumberField
            label="runs"
            value={repeats}
            onChange={(v) => set({ repeats: v })}
            min={1}
            max={20}
            step={1}
            integer
            ladder={[1, 5, 10]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} step={1} integer />
          <span className="text-xs text-muted-foreground">
            {running ? `training: ${Math.round(job.progress * 100)}%` : ''}
          </span>
        </>
      }
      readouts={[
        {
          label: 'episodes before G is first reached: $\\varepsilon$-greedy / bonus',
          value: study
            ? `${formatNumber(study['epsilon-greedy'].firstGoal)} / ${formatNumber(study['count-bonus'].firstGoal)}`
            : '–',
        },
        {
          label: 'share of cells entered: $\\varepsilon$-greedy / bonus',
          value: study
            ? `${Math.round(study['epsilon-greedy'].coverage * 100)}% / ${Math.round(study['count-bonus'].coverage * 100)}%`
            : '–',
        },
      ]}
    >
      <div className="flex flex-col gap-4" style={{ opacity: running ? 0.6 : 1 }}>
        <div className="grid gap-4 md:grid-cols-2">
          <ResponsiveChart className="min-w-0" aspect={GRID_W / GRID_H} build={buildEpsilon} />
          <ResponsiveChart className="min-w-0" aspect={GRID_W / GRID_H} build={buildBonus} />
        </div>
        <ResponsiveChart className="min-w-0" aspect={720 / 220} build={buildReach} />
      </div>
    </FigureFrame>
  )
}
