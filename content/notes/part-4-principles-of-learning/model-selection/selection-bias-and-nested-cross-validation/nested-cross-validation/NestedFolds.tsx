import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, polygons, type Polygon } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../../_shared/figureHooks'
import type { NestedFoldsInput, NestedFoldsResult } from '../_shared/selection-studies.stage'

const TEST_ROWS = 4000
const TRAINING = 0
const VALIDATION = 1
const OUTER_TEST = 2
const CATEGORIES = ['training', 'validation (inner)', 'outer test']

/** A finished study and the design it was run with. */
type Study = { input: NestedFoldsInput; result: NestedFoldsResult }

/**
 * One rectangle per run of equal codes along each row of a grid (row r drawn from r + 0.5 to r + 1.5, column i from
 * i − 0.5 to i + 0.5), one legend name per code.
 */
function cellShapes(grid: readonly (readonly number[])[], colours: readonly string[]): Polygon[] {
  const out: Polygon[] = []
  grid.forEach((row, r) => {
    const y = r + 1
    let start = 0
    for (let i = 1; i <= row.length; i++) {
      if (i < row.length && row[i] === row[start]) continue
      const code = row[start] ?? 0
      out.push({
        name: CATEGORIES[code],
        colour: colours[code],
        opacity: 0.85,
        edges: false,
        points: [
          [start - 0.5, y - 0.5],
          [i - 0.5, y - 0.5],
          [i - 0.5, y + 0.5],
          [start - 0.5, y + 0.5],
        ],
      })
      start = i
    }
  })
  return out
}

/** Nested cross-validation of a search over feature pairs: the two levels of folds, and the scores each level gives. */
export function NestedFolds() {
  const tk = useTokens()
  const { values: state, set } = useParams({ n: 60, pairs: 10, separation: 0, outerK: 5, innerK: 5, shown: 1, seed: 2 })
  const { n, pairs, separation, outerK, innerK, seed } = state
  // The nested search fits every candidate on every inner split of every outer fold: it runs in the stage worker.
  const stages = useMemo(() => {
    const input: NestedFoldsInput = { n, pairs, separation, outerK, innerK, seed, testRows: TEST_ROWS }
    return [
      contentStage<undefined, NestedFoldsResult>({
        name: 'cross-validating',
        module: 'selection-bias-and-nested-cross-validation/_shared/selection-studies',
        fn: 'nestedFolds',
        input: () => input,
      }),
      { name: 'done', weight: 0, run: (result: NestedFoldsResult): Study => ({ input, result }) },
    ]
  }, [n, pairs, separation, outerK, innerK, seed])
  const job = useJob<Study>({ stages, inputs: [stages] })
  const study = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'
  const design = study?.input
  const result = study?.result
  const shown = Math.min(state.shown, design?.outerK ?? outerK) - 1
  const colours = useMemo(() => [tk.tab0, tk.tab1, tk.tab2], [tk])

  const grids = useMemo(() => {
    if (!result || !design) return undefined
    const folds = result.perFold
    // Outer level: each outer split's training rows and outer test rows.
    const outer = folds.map(({ fold }) => {
      const line = new Array<number>(design.n).fill(TRAINING)
      for (const i of fold.test) line[i] = OUTER_TEST
      return line
    })
    // Inner level, for the outer fold shown: the inner splits of that fold's training rows (rows of the data).
    const shownFold = folds[Math.min(shown, folds.length - 1)]
    const inner = shownFold.inner.map((split) => {
      const line = new Array<number>(design.n).fill(OUTER_TEST)
      for (const i of split.train) line[i] = TRAINING
      for (const i of split.test) line[i] = VALIDATION
      return line
    })
    return { outer, inner }
  }, [result, design, shown])

  const rowsN = design?.n ?? n
  const buildGrid = useCallback(
    (grid: readonly (readonly number[])[] | undefined, count: number, label: string, title: string) => (fig: Figure) =>
      cartesian(grid ? [polygons(cellShapes(grid, colours))] : [], {
        figure: fig,
        title,
        x: { label: 'row', limits: [-0.5, rowsN - 0.5] },
        y: { label, limits: [0.5, count + 0.5], ticks: { interval: 1 } },
      }),
    [colours, rowsN],
  )
  const outerCount = design?.outerK ?? outerK
  const innerCount = grids?.inner.length ?? design?.innerK ?? innerK
  const buildOuter = useMemo(
    () => buildGrid(grids?.outer, outerCount, 'outer split', 'outer splits'),
    [buildGrid, grids, outerCount],
  )
  const buildInner = useMemo(
    () =>
      buildGrid(
        grids?.inner,
        innerCount,
        `inner split of outer fold ${shown + 1}`,
        `inner splits inside outer fold ${shown + 1}`,
      ),
    [buildGrid, grids, innerCount, shown],
  )
  const buildScores = useCallback(
    (fig: Figure) => {
      const opacity = stale ? 0.4 : 1
      const ends = [0.5, outerCount + 0.5]
      const perFold = result?.perFold ?? []
      const foldIndex = perFold.map((_, f) => f + 1)
      return cartesian(
        [
          lines([
            { name: 'chance', x: ends, y: [0.5, 0.5], colour: tk.muted, dash: 'dashed' },
            ...(result
              ? [
                  {
                    name: 'unnested estimate',
                    x: ends,
                    y: [result.unnestedScore, result.unnestedScore],
                    colour: tk.tab1,
                    dash: 'dashed' as const,
                  },
                  {
                    name: 'nested estimate',
                    x: ends,
                    y: [result.nestedScore, result.nestedScore],
                    colour: tk.tab2,
                    dash: 'dashed' as const,
                  },
                  { name: 'final model, true accuracy', x: ends, y: [result.truth, result.truth], colour: tk.fg },
                ]
              : []),
          ]),
          ...(perFold.length
            ? [
                points([
                  {
                    name: 'best inner CV accuracy',
                    x: foldIndex,
                    y: perFold.map((f) => f.innerScore),
                    colour: tk.tab1,
                    opacity,
                  },
                  {
                    name: 'outer test accuracy',
                    x: foldIndex,
                    y: perFold.map((f) => f.outerScore),
                    colour: tk.tab2,
                    opacity,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: 'scores per outer fold',
          x: { label: 'outer fold', limits: [0.5, outerCount + 0.5], ticks: { interval: 1 } },
          y: { label: 'accuracy', limits: [0, 1] },
        },
      )
    },
    [result, outerCount, stale, tk],
  )

  const field = (
    key: 'n' | 'pairs' | 'outerK' | 'innerK' | 'shown' | 'seed',
    label: string,
    min: number,
    max: number,
    ladder?: number[],
  ) => (
    <NumberField
      label={label}
      value={state[key]}
      onChange={(v) => set({ [key]: v })}
      min={min}
      max={max}
      integer
      ladder={ladder ?? false}
      slider={false}
    />
  )
  const perFold = result?.perFold ?? []
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The two loops of nested cross-validation"
      controls={
        <>
          {field('n', 'rows n', 30, 200, [40, 60, 100])}
          {field('pairs', 'candidates J', 2, 50, [5, 10, 30])}
          <NumberField
            label="signal in pair 0 (separation)"
            value={state.separation}
            onChange={(v) => set({ separation: v })}
            min={0}
            max={2.5}
            step={0.1}
          />
          {field('outerK', 'outer folds', 2, 10, [3, 5, 10])}
          {field('innerK', 'inner folds', 2, 10, [3, 5, 10])}
          {field('shown', 'outer fold shown', 1, 10)}
          {field('seed', 'seed', 1, 999)}
        </>
      }
      caption="A search picks one of J candidate classifiers (5-nearest neighbours on one feature pair each) by stratified cross-validation. Top: the outer splits; each outer test fold (green) is held out from the whole search. Middle: inside the outer fold shown, the search runs its own inner splits over that fold's training rows only, training (blue) and validating (orange) every candidate; the outer test rows are never touched. Bottom, per outer fold: the best inner cross-validation accuracy (orange), which chose the candidate, and the accuracy of the chosen, refitted candidate on the outer test fold (green). The dashed lines are their averages: the unnested estimate (the search run once on all rows) and the nested estimate. The solid line in the text colour is the true accuracy of the final model, the search refitted on all rows, measured on 4,000 fresh rows. At separation 0 the labels are noise, the true accuracy is 0.5, the inner scores sit well above it and the outer scores scatter around it. With signal, the outer folds that choose pair 0 score near the truth."
      readouts={
        result
          ? [
              { label: 'candidate chosen per outer fold', value: perFold.map((f) => String(f.j)).join(', ') },
              { label: 'unnested (best inner mean, all rows)', value: formatNumber(result.unnestedScore) },
              { label: 'nested (mean outer score)', value: formatNumber(result.nestedScore) },
              { label: `final model (pair ${result.chosen}), true accuracy`, value: formatNumber(result.truth) },
            ]
          : [{ label: 'status', value: `computing… ${Math.round(job.progress * 100)}%` }]
      }
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / (60 + 22 * outerCount)} build={buildOuter} />
        <ResponsiveChart aspect={720 / (60 + 22 * innerCount)} build={buildInner} />
        <ResponsiveChart aspect={720 / 240} build={buildScores} />
      </div>
    </FigureFrame>
  )
}
