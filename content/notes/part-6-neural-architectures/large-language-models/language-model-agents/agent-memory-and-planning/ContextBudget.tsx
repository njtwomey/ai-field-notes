import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { slotColour } from '../../../_shared/axis-helpers'
import {
  longTask,
  runStrategy,
  STRATEGIES,
  STRATEGY_LABELS,
  WORKED_TASK,
  type BudgetOptions,
} from '../_shared/context-budget'

type TaskId = 'worked' | 'long'
const TASKS = [
  { value: 'worked' as TaskId, label: 'worked example (6 steps)' },
  { value: 'long' as TaskId, label: 'long task (30 steps)' },
]
const DEFAULT_BUDGET: Readonly<Record<TaskId, number>> = { worked: 4000, long: 16000 }
const MAX_BUDGET: Readonly<Record<TaskId, number>> = { worked: 8000, long: 32000 }

/** Context read per call under four memory strategies, and which facts survive to the final call. */
export function ContextBudget() {
  const t = useTokens()
  const { values, set } = useParams({
    task: 'worked' as TaskId,
    seed: 0,
    budget: 4000,
    retention: 0.7,
    recall: 0.8,
  })
  const { task: taskId, seed, budget, retention, recall } = values
  const task = useMemo(() => (taskId === 'worked' ? WORKED_TASK : longTask(30, seed)), [taskId, seed])
  const options: BudgetOptions = useMemo(
    () => ({
      budget,
      summary: taskId === 'worked' ? 200 : 400,
      retention,
      recall,
      retrieved: 3,
      note: 100,
    }),
    [budget, taskId, retention, recall],
  )
  const runs = useMemo(() => STRATEGIES.map((s) => runStrategy(task, s, options)), [task, options])
  const steps = useMemo(() => task.observations.map((_, i) => i + 1), [task])
  const allTokens = task.prompt + task.observations.reduce((a, b) => a + b + task.action, 0)
  const yRange = useHeldRange([0, 1.08 * Math.max(allTokens, budget)], `${taskId}-${seed}`)
  const none = runs[0]

  const buildContext = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = [
        lines(
          runs.map((r, k) => ({
            x: steps,
            y: r.context,
            name: STRATEGY_LABELS[STRATEGIES[k] ?? 'none'],
            colour: slotColour(t, k),
            markers: true,
          })),
        ),
      ]
      if (none?.overflow !== undefined) {
        const at = none.overflow
        layers.push(
          points([
            {
              x: [at],
              y: [none.context[at - 1] ?? 0],
              name: 'exceeds the window',
              colour: t.fg,
              symbol: 'diamond',
              size: 10,
            },
          ]),
        )
      }
      return cartesian(layers, {
        figure: fig,
        x: { label: 'step', limits: [0.5, steps.length + 0.5] },
        y: { label: 'tokens read by the next call', limits: yRange },
      })
    },
    [runs, steps, none, yRange, t],
  )

  const buildFacts = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            runs.map((r, k) => ({
              x: steps,
              y: r.available,
              name: STRATEGY_LABELS[STRATEGIES[k] ?? 'none'],
              colour: slotColour(t, k),
              markers: true,
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'step whose fact is needed', limits: [0.5, steps.length + 0.5] },
          y: { label: 'probability it is available at the end', limits: [0, 1.05] },
        },
      ),
    [runs, steps, t],
  )

  const mean = (xs: readonly number[]) => xs.reduce((a, b) => a + b, 0) / Math.max(1, xs.length)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What an agent keeps in a fixed context window"
      caption="Each step adds a turn: the agent's action and a tool observation that carries one fact. The upper chart shows the tokens the model reads at the call after each step. Without management the context grows until it exceeds the window (diamond) and the task fails. Truncation keeps the latest turns that fit. Summarisation replaces the oldest turns with a fixed-size summary once the window is full, down to half the window. External memory keeps the latest turn and retrieves three 100-token notes. The lower chart gives the probability that each step's fact is still available at the final call: lost under truncation, kept with probability equal to the retention per summarisation, and found with the retrieval recall. Drag the pink horizontal line to change the window."
      controls={
        <>
          <Choice
            label="task"
            value={taskId}
            options={TASKS}
            onChange={(v) => set({ task: v, budget: DEFAULT_BUDGET[v] })}
            width="auto"
          />
          {taskId === 'long' ? (
            <NumberField
              label="seed"
              value={seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={999}
              step={1}
              integer
            />
          ) : null}
          <NumberField
            label="summary keeps a fact"
            value={retention}
            onChange={(v) => set({ retention: v })}
            min={0}
            max={1}
            step={0.05}
            ladder={[0.5, 0.7, 0.9]}
          />
          <NumberField
            label="retrieval recall"
            value={recall}
            onChange={(v) => set({ recall: v })}
            min={0}
            max={1}
            step={0.05}
            ladder={[0.6, 0.8, 0.95]}
          />
        </>
      }
      readouts={[
        { label: 'window', value: `${formatNumber(budget)} tokens` },
        {
          label: 'no management',
          value:
            none?.overflow === undefined
              ? `fits; reads ${formatNumber(none?.read ?? 0)}`
              : `exceeds the window at step ${none.overflow}`,
        },
        ...runs.slice(1).map((r, k) => ({
          label: STRATEGY_LABELS[STRATEGIES[k + 1] ?? 'none'],
          value: `reads ${formatNumber(r.read)}; facts kept ${formatNumber(mean(r.available))}`,
        })),
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.2}
        build={buildContext}
        overlay={
          <DraggableLine
            colour={t.tab4}
            axis="y"
            value={budget}
            onChange={(y) => set({ budget: Math.min(MAX_BUDGET[taskId], Math.max(1000, Math.round(y / 100) * 100)) })}
            min={1000}
            max={MAX_BUDGET[taskId]}
            step={100}
            label="window"
          />
        }
      />
      <ResponsiveChart aspect={720 / 240} narrowAspect={1.3} build={buildFacts} />
    </FigureFrame>
  )
}
