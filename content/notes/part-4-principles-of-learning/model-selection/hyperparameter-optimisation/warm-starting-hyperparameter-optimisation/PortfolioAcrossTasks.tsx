import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, lines, points, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { averageRankOrder, greedyPortfolio, leaveOneTaskOut, portfolioLoss } from '../_shared/portfolio'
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
const SIDES: LabelSide[] = ['right', 'top', 'bottom', 'left']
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
type LabelSide = 'right' | 'top' | 'bottom' | 'left'

/**
 * A side for each numbered point whose label box (in data units of the map, about 38 px a unit) misses the other
 * points and the labels already placed: neighbouring grid cells are a quarter unit apart, so labels to the right
 * collide.
 */
function labelSides(xy: readonly (readonly [number, number])[], labels: readonly string[]): LabelSide[] {
  const R = 0.12 // a point's half-size
  const H = 0.16 // half the label height
  const boxes: [number, number, number, number][] = xy.map(([x, y]) => [x - R, y - R, x + R, y + R])
  const placed: [number, number, number, number][] = []
  const hit = (a: [number, number, number, number], b: [number, number, number, number]) =>
    a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3]
  return xy.map(([x, y], i) => {
    const w = 0.11 * labels[i].length
    const options: [LabelSide, [number, number, number, number]][] = [
      ['right', [x + R, y - H, x + R + 2 * w, y + H]],
      ['top', [x - w, y + R, x + w, y + R + 2 * H]],
      ['bottom', [x - w, y - R - 2 * H, x + w, y - R]],
      ['left', [x - R - 2 * w, y - H, x - R, y + H]],
    ]
    const free = options.find(
      ([, box]) => !boxes.some((b, j) => j !== i && hit(box, b)) && !placed.some((b) => hit(box, b)),
    )
    const [side, box] = free ?? options[0]
    placed.push(box)
    return side
  })
}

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

  const sides = useMemo(
    () =>
      labelSides(
        members.map((c) => [CONFIGS[c][1], CONFIGS[c][0]] as const),
        members.map((_, s) => String(s + 1)),
      ),
    [members],
  )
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
            // One set per label side, empty sides skipped; the first carries the legend name.
            ...SIDES.map((side) => members.map((_, s) => s).filter((s) => sides[s] === side))
              .map((at, k) => ({ side: SIDES[k], at }))
              .filter(({ at }) => at.length > 0)
              .map(({ side, at }, k) => ({
                ...(k === 0 ? { name: 'portfolio member' } : {}),
                x: at.map((s) => CONFIGS[members[s]][1]),
                y: at.map((s) => CONFIGS[members[s]][0]),
                labels: at.map((s) => String(s + 1)),
                labelPosition: side,
                labelColour: t.fg,
                colour: t.fg,
              })),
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
          // Shrink the box to the grid rather than widen the C range past it (the colour bar narrows the plot).
          adjustable: 'box',
          x: { label: '$\\log_{10} \\gamma$', limits: [-3.125, 2.125] },
          y: { label: '$\\log_{10} C$', limits: [-2.125, 3.125] },
        },
      ),
    [field, members, sides, task, heldOut, t],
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
          referenceLines({ y: [ORACLE] }, { colour: t.muted, dash: 'dashed' }),
          // Labelled below the line at its left end: every curve runs above it.
          points([
            {
              x: [0.5],
              y: [ORACLE],
              labels: ['each task’s own best'],
              labelColour: t.muted,
              labelPosition: 'right',
              labelOffset: [4, 9],
              symbol: 'none',
            },
          ]),
        ],
        {
          figure: fig,
          title: 'best member’s error against portfolio size',
          x: {
            label: 'portfolio size $k$',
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
      readouts={[
        { label: 'greedy, in-sample', value: formatNumber(result.inSample[last]), group: `at k = ${size}` },
        { label: 'greedy, task left out', value: formatNumber(result.heldOut[last]), group: `at k = ${size}` },
        { label: 'average rank, in-sample', value: formatNumber(result.rank[last]), group: `at k = ${size}` },
        { label: 'each task’s own best', value: formatNumber(ORACLE), group: `at k = ${size}` },
        ...(task >= 0
          ? [
              { label: 'portfolio’s best error', value: formatNumber(result.perTask[task][last]), group: heldOut },
              { label: 'task’s own best', value: formatNumber(TASK_BEST[task].error), group: heldOut },
            ]
          : []),
      ]}
      title="A portfolio chosen on six tasks, scored on the seventh"
      caption="Seven tuning tables: the cross-validated error of an RBF support vector machine on a $21 \times 21$ grid of $\log_{10} C$ and $\log_{10} \gamma$, on seven small classification tasks, so 441 candidate configurations. Left: the mean error over the tasks, with the greedy portfolio's members numbered in the order they were added. Choose a task to leave out: the map then shows that task's error, the numbers are the portfolio built on the other six, and the green point marks the task's own best setting. Right: the mean over tasks of the best member's error, against the portfolio size. Orange is in-sample (the tasks that chose the portfolio score it); green leaves each task out in turn and scores it with the portfolio built on the other six; blue (dashed) orders the candidates by average rank instead of greedily. The grey dashed line is the mean of each task's own best error."
      controls={
        <>
          <NumberField
            label="portfolio size $k$"
            value={size}
            onChange={(v) => set({ size: v })}
            min={1}
            max={30}
            integer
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
      </div>
    </FigureFrame>
  )
}
