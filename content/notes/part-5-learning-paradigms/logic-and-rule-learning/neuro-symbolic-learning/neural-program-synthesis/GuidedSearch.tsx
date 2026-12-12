import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import {
  FUNCTIONS,
  type GuidedSearchInput,
  type GuidedSearchResult,
  programText,
  TEST_TASKS,
} from '../_shared/list-programs'

/** The search space: programs of one to three of the twelve functions. */
const SPACE = 12 + 12 ** 2 + 12 ** 3
const LOG_MAX = Math.log10(2000)
const INDICES = FUNCTIONS.map((_, f) => f)

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** The fraction of test tasks solved within each number of checked programs, as a step curve on log10 counts. */
function solvedCurve(checked: readonly number[]): { x: number[]; y: number[] } {
  const sorted = [...checked].sort((a, b) => a - b).filter((v) => v <= SPACE)
  const n = checked.length
  return {
    x: [0, ...sorted.flatMap((v) => [Math.log10(v), Math.log10(v)]), LOG_MAX],
    y: [0, ...sorted.flatMap((_, k) => [k / n, (k + 1) / n]), sorted.length / n],
  }
}

const within = (checked: readonly number[] | undefined, budget: number) =>
  checked && checked.length ? checked.filter((v) => v <= budget).length / checked.length : Number.NaN
const median = (v: readonly number[] | undefined) => {
  if (!v || !v.length) return Number.NaN
  const s = [...v].sort((a, b) => a - b)
  return ((s[Math.floor((s.length - 1) / 2)] ?? 0) + (s[Math.ceil((s.length - 1) / 2)] ?? 0)) / 2
}
const pct = (v: number) => (Number.isFinite(v) ? `${Math.round(100 * v)}%` : '—')
const num = (v: number) => (Number.isFinite(v) ? formatNumber(v, { digits: 3 }) : '—')
const list = (xs: readonly number[]) => `[${xs.join(', ')}]`

/**
 * DeepCoder-style search on a list DSL: an MLP trained in the worker predicts which of twelve functions a program
 * uses from its input-output examples, and enumeration checks programs in order of that prediction instead of by
 * size. The plot counts the programs checked on 100 held-out tasks; the bars show one task's predictions.
 */
export function GuidedSearch() {
  const t = useTokens()
  const { values, set } = useParams({ tasks: 1000, examples: 5, epochs: 15, rate: 0.02, seed: 1, task: 1, budget: 100 })
  const { tasks, examples, epochs, rate, seed, task, budget } = values

  const stages = useMemo(() => {
    const input: GuidedSearchInput = { tasks, examples, epochs, rate, seed }
    return [
      contentStage<undefined, GuidedSearchResult>({
        name: 'training the attribute predictor and searching',
        module: 'neural-program-synthesis/guided-search',
        fn: 'runGuidedSearch',
        input: () => input,
      }),
    ]
  }, [tasks, examples, epochs, rate, seed])
  const job = useJob<GuidedSearchResult>({ stages, inputs: [tasks, examples, epochs, rate, seed] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'
  const i = Math.min(Math.max(task, 1), TEST_TASKS) - 1

  const buildSearch = useCallback(
    (fig: Figure) => {
      const size = result ? solvedCurve(result.bySize) : { x: [], y: [] }
      const prior = result ? solvedCurve(result.byPrior) : { x: [], y: [] }
      const oracle = result ? solvedCurve(result.byOracle) : { x: [], y: [] }
      const marks = result ? [result.bySize[i] ?? 1, result.byPrior[i] ?? 1].filter((c) => c <= SPACE) : []
      const sources = result ? [result.bySize, result.byPrior] : []
      return cartesian(
        [
          lines([
            { name: 'enumeration by size', x: size.x, y: size.y, colour: t.tab1, width: 2, opacity: stale ? 0.5 : 1 },
            {
              name: 'ordered by the learnt prior',
              x: prior.x,
              y: prior.y,
              colour: t.tab0,
              width: 2.5,
              opacity: stale ? 0.5 : 1,
            },
            {
              name: 'ordered by the true functions',
              x: oracle.x,
              y: oracle.y,
              colour: t.tab2,
              width: 2,
              dash: 'dashed',
              opacity: stale ? 0.5 : 1,
            },
          ]),
          ...(marks.length === 2
            ? [
                points([
                  {
                    name: `test task ${task}`,
                    x: marks.map((c) => Math.log10(c)),
                    y: marks.map((c, k) => within(sources[k], c)),
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 9,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'test tasks solved against programs checked',
          x: {
            label: 'programs checked (log scale)',
            limits: [0, LOG_MAX],
            ticks: { interval: 1 },
            format: (v: number) => formatNumber(10 ** v, { digits: 4 }),
          },
          y: { label: 'fraction of test tasks solved', limits: [0, 1] },
        },
      )
    },
    [result, stale, i, task, t],
  )

  const buildBars = useCallback(
    (fig: Figure) => {
      const q = result?.q[i] ?? []
      const truth = new Set(result?.truth[i] ?? [])
      const used = INDICES.filter((f) => truth.has(f))
      const unused = INDICES.filter((f) => !truth.has(f))
      const bars = (fs: number[], name: string, colour: string) =>
        fs.length && q.length
          ? [
              histogram(fs, {
                bins: fs.flatMap((k) => [k - 0.4, k + 0.4]),
                weights: fs.map((f) => q[f] ?? 0),
                name,
                colour,
                opacity: stale ? 0.5 : 1,
              }),
            ]
          : []
      return cartesian([...bars(used, 'in the program', t.tab0), ...bars(unused, 'not in the program', t.muted)], {
        figure: fig,
        title: `predicted probability of each function, test task ${task}`,
        x: {
          label: '',
          limits: [-0.6, FUNCTIONS.length - 0.4],
          ticks: { interval: 1, rotate: 40 },
          format: (v: number) => (Number.isInteger(v) ? (FUNCTIONS[v]?.name ?? '') : ''),
        },
        y: { label: 'predicted probability', limits: [0, 1] },
      })
    },
    [result, stale, i, task, t],
  )

  const shown = result?.tasks[i] ?? []
  const truth = result?.truth[i]
  const byPrior = result?.foundByPrior[i]
  const bySize = result?.foundBySize[i]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Neural-guided enumeration"
      caption={`Tasks are programs of three functions from a twelve-function list language (sorting, reversing, five maps, four filters, a running sum), each shown by its examples: random inputs of 3 to 6 integers in [−5, 5] and their outputs. A 24-64-64-12 network (omai-engine's mlp, trained by fit with Adam on binary cross-entropy) reads each example and averages its twelve logits over the task's examples, predicting which functions the program uses. Search checks the ${formatNumber(SPACE)} programs of one to three functions until one maps every example input to its output. Orange: by size, then in a fixed order. Blue: by the predicted probability of the set of functions a program uses. Green, dashed: the same order with the true set known, the best a perfect predictor achieves. The test tasks are 100 programs of three functions that no shorter program solves. At the defaults (seed 1) the median count falls from 633 by size to 131 with the learnt prior, and 40 of the 100 tasks are solved within 100 checks, against none by size. Drag the vertical line to set the search budget; the diamonds mark the chosen test task, whose predictions the bars show (blue: functions in its program). Training size, examples per task, epochs and rate are typed fields.${stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (Training failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <NumberField
            label="training tasks"
            value={tasks}
            onChange={(v) => set({ tasks: v })}
            min={100}
            max={5000}
            step={100}
            integer
            ladder={[300, 1000, 3000]}
          />
          <NumberField
            label="examples per task"
            value={examples}
            onChange={(v) => set({ examples: v })}
            min={1}
            max={5}
            step={1}
            integer
            ladder={[1, 2, 3, 5]}
          />
          <NumberField
            label="epochs"
            value={epochs}
            onChange={(v) => set({ epochs: v })}
            min={1}
            max={60}
            step={1}
            integer
            ladder={[5, 15, 40]}
          />
          <NumberField
            label="learning rate"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.0005}
            max={0.2}
            step={0.001}
            ladder={[0.005, 0.02, 0.05]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
          <NumberField
            label="test task"
            value={task}
            onChange={(v) => set({ task: v })}
            min={1}
            max={TEST_TASKS}
            step={1}
            integer
          />
          <NumberField
            label="search budget"
            value={budget}
            onChange={(v) => set({ budget: v })}
            min={1}
            max={SPACE}
            step={1}
            integer
            ladder={[10, 100, 1000]}
          />
        </>
      }
      readouts={[
        { label: 'median checked, by size', value: num(median(result?.bySize)) },
        { label: 'median checked, learnt prior', value: num(median(result?.byPrior)) },
        { label: 'median checked, true functions', value: num(median(result?.byOracle)) },
        {
          label: `solved within ${formatNumber(budget)} (size / prior / true)`,
          value: `${pct(within(result?.bySize, budget))} / ${pct(within(result?.byPrior, budget))} / ${pct(within(result?.byOracle, budget))}`,
        },
        { label: 'attribute ROC AUC', value: num(result?.auc ?? Number.NaN) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.3}
        build={buildSearch}
        overlay={
          <DraggableLine
            axis="x"
            value={Math.log10(Math.min(Math.max(budget, 1), SPACE))}
            onChange={(v) => set({ budget: Math.min(SPACE, Math.max(1, Math.round(10 ** v))) })}
            min={0}
            max={Math.log10(SPACE)}
            step={0.01}
            label="budget"
          />
        }
      />
      <div className="grid gap-3 md:grid-cols-[minmax(0,1.1fr)_minmax(0,0.9fr)]">
        <ResponsiveChart aspect={1.5} build={buildBars} />
        <div className="h-64 overflow-auto font-mono text-xs leading-relaxed">
          <div className="mb-1 text-muted-foreground">examples of test task {task}</div>
          {shown.map((e, k) => (
            <div key={k}>
              {list(e.input)} → {list(e.output)}
            </div>
          ))}
          <div className="mt-2 text-muted-foreground">generating program</div>
          <div>{truth ? programText(truth) : '—'}</div>
          <div className="mt-2 text-muted-foreground">
            first consistent, learnt prior ({result ? formatNumber(result.byPrior[i] ?? 0) : '—'} checked)
          </div>
          <div>{byPrior ? programText(byPrior) : 'none'}</div>
          <div className="mt-2 text-muted-foreground">
            first consistent, by size ({result ? formatNumber(result.bySize[i] ?? 0) : '—'} checked)
          </div>
          <div>{bySize ? programText(bySize) : 'none'}</div>
        </div>
      </div>
    </FigureFrame>
  )
}
