import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, lines, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { averageRankOrder, greedyPortfolio, leaveOneTaskOut, portfolioLoss } from '../_shared/portfolio'
import { ReadoutGroups } from '../_shared/ReadoutGroups'
import { SVM_TABLES } from '../_shared/svmSurface'

/** Seven tasks, each a 21 × 21 table of cross-validated SVM error over (log10 C, log10 γ). */
const TASKS = SVM_TABLES.tasks.map((t) => t.name)
const LOG_C = [...SVM_TABLES.logC]
const LOG_GAMMA = [...SVM_TABLES.logGamma]
/** error[t][i][j]: task t at (log10 C_i, log10 γ_j). */
const ERROR = SVM_TABLES.tasks.map((t) => t.error.map((row) => [...row]))
/** The configurations as (log10 C, log10 γ) rows, row k = i nγ + j, and the configuration by task table, 441 × 7. */
const CONFIGS = LOG_C.flatMap((c) => LOG_GAMMA.map((g) => [c, g]))
const TABLE = CONFIGS.map((_, k) => ERROR.map((e) => e[Math.floor(k / LOG_GAMMA.length)][k % LOG_GAMMA.length]))
/** The mean error over the tasks at each grid point. */
const MEAN_ERROR = LOG_C.map((_, i) => LOG_GAMMA.map((_, j) => ERROR.reduce((a, t) => a + t[i][j], 0) / TASKS.length))
/** Each task's lowest error, and the configuration that reaches it. */
const TASK_BEST = TASKS.map((_, t) => {
  const column = TABLE.map((row) => row[t])
  const c = column.indexOf(Math.min(...column))
  return { config: c, error: column[c] }
})
/** The mean over tasks of each task's own best error: what one tuned configuration per task would reach. */
const ORACLE = TASK_BEST.reduce((a, b) => a + b.error, 0) / TASKS.length
/** Candidates ordered by their average rank over the tasks, the baseline ordering. */
const BY_RANK = averageRankOrder(TABLE)

type HeldOut = string
const HELD_OUT: { value: HeldOut; label: string }[] = [
  { value: 'none', label: 'none (all seven choose)' },
  ...TASKS.map((t) => ({ value: t, label: t })),
]

/**
 * A greedy portfolio of SVM configurations chosen on seven tuning tables: its mean best error on the tasks that chose
 * it, on each task left out in turn, and the average-rank ordering it is set against.
 */
export function PortfolioAcrossTasks() {
  const t = useTokens()
  const { values, set } = useParams({ size: 8, heldOut: 'none' as HeldOut })
  const { size, heldOut } = values

  const result = useMemo(() => {
    const greedy = greedyPortfolio(TABLE, size)
    const loto = leaveOneTaskOut(TABLE, size)
    const rank = Array.from({ length: size }, (_, s) => portfolioLoss(TABLE, BY_RANK.slice(0, s + 1)))
    return {
      order: greedy.order,
      inSample: greedy.loss,
      heldOut: loto.mean,
      perTask: loto.loss,
      lotoOrder: loto.order,
      rank,
    }
  }, [size])

  const sizes = Array.from({ length: size }, (_, s) => s + 1)
  const task = heldOut === 'none' ? -1 : TASKS.indexOf(heldOut)
  const members = task < 0 ? result.order : result.lotoOrder[task]
  const field = task < 0 ? MEAN_ERROR : ERROR[task]
  const last = size - 1

  const buildMap = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(field, {
            x: LOG_GAMMA,
            y: LOG_C,
            smooth: 'cells',
            ramp: palette.sequential,
            range: [0, 0.5],
            label: 'validation error',
          }),
          points([
            {
              name: 'portfolio member',
              x: members.map((c) => CONFIGS[c][1]),
              y: members.map((c) => CONFIGS[c][0]),
              labels: members.map((_, s) => String(s + 1)),
              labelColour: t.fg,
              colour: t.fg,
            },
            ...(task >= 0
              ? [
                  {
                    name: 'the task’s best setting',
                    x: [CONFIGS[TASK_BEST[task].config][1]],
                    y: [CONFIGS[TASK_BEST[task].config][0]],
                    colour: t.tab2,
                    size: 11,
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          title: task < 0 ? 'mean error, all tasks' : `error on ${heldOut}`,
          aspect: 'equal',
          x: { label: 'log₁₀ γ', limits: [-3.125, 2.125] },
          y: { label: 'log₁₀ C', limits: [-2.125, 3.125] },
        },
      ),
    [field, members, task, heldOut, t],
  )
  const buildCurves = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'greedy, in-sample', x: sizes, y: result.inSample, colour: t.tab1, width: 2, markers: true },
            { name: 'greedy, task left out', x: sizes, y: result.heldOut, colour: t.tab2, width: 2, markers: true },
            {
              name: 'average rank, in-sample',
              x: sizes,
              y: result.rank,
              colour: t.tab0,
              width: 2,
              dash: 'dashed',
              markers: true,
            },
          ]),
          referenceLines(
            { y: [{ value: ORACLE, label: 'each task’s own best' }] },
            { colour: t.muted, dash: 'dashed' },
          ),
        ],
        {
          figure: fig,
          title: 'best member’s error against portfolio size',
          x: {
            label: 'portfolio size s',
            limits: [0.5, Math.max(size, 2) + 0.5],
            ticks: { interval: Math.max(1, Math.ceil(size / 10)) },
            format: (v) => (Number.isInteger(v) ? String(v) : ''),
          },
          y: { label: 'mean over tasks of the best member’s error', limits: [0.06, 0.2] },
        },
      ),
    [sizes, result, size, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A portfolio chosen on six tasks, scored on the seventh"
      caption="Seven tuning tables: the cross-validated error of an RBF support vector machine on a 21 × 21 grid of log₁₀ C and log₁₀ γ, on seven small classification tasks, so 441 candidate configurations. Left: the mean error over the tasks, with the greedy portfolio's members numbered in the order they were added. Choose a task to leave out: the map then shows that task's error, the numbers are the portfolio built on the other six, and the green point marks the task's own best setting. Right: the mean over tasks of the best member's error, against the portfolio size. Orange is in-sample (the tasks that chose the portfolio score it); green leaves each task out in turn and scores it with the portfolio built on the other six; blue orders the candidates by average rank instead of greedily. The dashed line is the mean of each task's own best error."
      controls={
        <>
          <NumberField
            label="portfolio size k"
            value={size}
            onChange={(v) => set({ size: v })}
            min={1}
            max={30}
            integer
            slider={false}
            ladder={[1, 2, 4, 8, 16]}
          />
          <Select label="task left out" value={heldOut} options={HELD_OUT} onChange={(v) => set({ heldOut: v })} />
        </>
      }
    >
      <div className="flex w-full flex-col gap-3">
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <ResponsiveChart className="min-w-0" square build={buildMap} />
          <ResponsiveChart className="min-w-0" aspect={1} narrowAspect={1.2} build={buildCurves} />
        </div>
        <ReadoutGroups
          groups={[
            {
              title: `at k = ${size}`,
              items: [
                { label: 'greedy, in-sample', value: formatNumber(result.inSample[last]) },
                { label: 'greedy, task left out', value: formatNumber(result.heldOut[last]) },
                { label: 'average rank, in-sample', value: formatNumber(result.rank[last]) },
                { label: 'each task’s own best', value: formatNumber(ORACLE) },
              ],
            },
            ...(task >= 0
              ? [
                  {
                    title: heldOut,
                    items: [
                      { label: 'portfolio’s best error', value: formatNumber(result.perTask[task][last]) },
                      { label: 'task’s own best', value: formatNumber(TASK_BEST[task].error) },
                    ],
                  },
                ]
              : []),
          ]}
        />
      </div>
    </FigureFrame>
  )
}
