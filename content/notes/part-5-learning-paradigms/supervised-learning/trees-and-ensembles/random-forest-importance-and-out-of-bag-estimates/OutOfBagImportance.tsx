import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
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
import type { ImportanceInput, ImportanceResult } from '../_shared/importance'

const NAMES = ['x1', 'x2', 'x3', 'x4', 'x5', 'x6', 'x7', 'x8', 'x9', 'x10', 'ID']
const SLOTS = NAMES.map((_, k) => k + 1)

/** Out-of-bag against test error as trees are added, and impurity against permutation importance. */
export function OutOfBagImportance() {
  const t = useTokens()
  const { values, set } = useParams({ trees: 100, cardinality: 300, n: 300, seed: 1, b: 30 })
  const { trees, cardinality, n, seed, b } = values
  const input = useMemo((): ImportanceInput => ({ trees, cardinality, n, seed }), [trees, cardinality, n, seed])
  const stages = useMemo(
    () => [
      contentStage<undefined, ImportanceResult>({
        name: 'growing the forest',
        module: 'trees-and-ensembles/_shared/importance',
        fn: 'study',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<ImportanceResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<ImportanceResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const run = finished ?? last

  const curves = useMemo(() => {
    if (run === undefined) return { x: [] as number[], oob: [] as number[], test: [] as number[] }
    // Skip the first trees, whose out-of-bag average covers few rows.
    const from = Math.min(2, run.oob.length)
    return {
      x: run.oob.slice(from).map((_, k) => k + from + 1),
      oob: run.oob.slice(from),
      test: run.test.slice(from),
    }
  }, [run])
  const shownB = Math.min(b, run?.oob.length ?? b)

  const buildError = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'out-of-bag MSE', x: curves.x, y: curves.oob, colour: t.tab0, width: 2 },
            { name: 'test MSE (600 fresh rows)', x: curves.x, y: curves.test, colour: t.tab1, width: 2 },
            { name: 'noise variance', x: [1, trees], y: [1, 1], colour: t.muted, width: 1, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'trees $B$', limits: [1, trees] },
          y: { label: 'mean squared error', limits: [0, 14] },
        },
      ),
    [curves, trees, t],
  )

  const buildImportance = useCallback(
    (fig: Figure) => {
      if (run === undefined)
        return cartesian([], { figure: fig, x: { label: 'feature', limits: [0.4, 11.6] }, y: { label: 'importance' } })
      const left = SLOTS.map((k) => k - 0.2)
      const right = SLOTS.map((k) => k + 0.2)
      return cartesian(
        [
          histogram(left, {
            bins: left.flatMap((k) => [k - 0.18, k + 0.18]),
            weights: run.impurity,
            name: 'impurity (share of total)',
            colour: t.tab2,
          }),
          histogram(right, {
            bins: right.flatMap((k) => [k - 0.18, k + 0.18]),
            weights: run.permutation.map((v) => Math.max(0, v)),
            name: 'permutation (drop in test $R^2$)',
            colour: t.tab3,
          }),
        ],
        {
          figure: fig,
          x: { label: 'feature $x_1$ … $x_{10}$, ID', limits: [0.4, 11.6] },
          y: { label: 'importance', limits: [0, 0.6] },
        },
      )
    },
    [run, t],
  )

  const status = job.phase === 'running' ? ` (growing trees… ${Math.round(100 * job.progress)}%)` : ''
  const id = NAMES.length - 1
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Out-of-bag error and two importances"
      caption={`Friedman's first regression problem with ${n} training rows: ten uniform features of which $x_1$ to $x_5$ enter the target (noise variance 1), plus an ID-like feature with ${cardinality} equally likely values that is independent of everything. omai grows a regression forest of ${trees} trees, four candidate features per split. Left: the out-of-bag error (blue), each row predicted only by the trees whose bootstrap sample missed it, against the error on 600 fresh rows (orange), as trees are added; the noise variance is dashed grey. The out-of-bag curve lies above the test curve, most of all for small $B$, because each out-of-bag prediction averages only the 37% or so of the trees that missed its row; the gap narrows as trees are added, to within about a tenth at 100 trees. Right: impurity importance (green; the share of all squared-error decrease made by splits on each feature, from the training rows) and permutation importance (amber; omai's permutationImportance on the fresh rows, the drop in $R^2$ when one column is shuffled; negative values shown as 0). The five noise features and the ID take about a sixth of the impurity importance between them and none of the permutation importance; raising the ID's number of values raises its impurity importance. Drag the line to read off the errors at $B$.${status}`}
      controls={
        <>
          <NumberField
            label="trees"
            value={trees}
            onChange={(v) => set({ trees: v })}
            min={10}
            max={300}
            step={10}
            integer
            ladder={[50, 100, 200]}
          />
          <NumberField
            label="values of the ID feature"
            value={cardinality}
            onChange={(v) => set({ cardinality: v })}
            min={2}
            max={600}
            step={1}
            integer
            ladder={[2, 10, 50, 300]}
          />
          <NumberField
            label="training rows"
            value={n}
            onChange={(v) => set({ n: v })}
            min={100}
            max={600}
            step={50}
            integer
            ladder={[100, 300, 600]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={50} step={1} integer />
        </>
      }
      readouts={[
        { label: `out-of-bag MSE at B = ${shownB}`, value: run ? formatNumber(run.oob[shownB - 1]) : '…' },
        { label: `test MSE at B = ${shownB}`, value: run ? formatNumber(run.test[shownB - 1]) : '…' },
        {
          label: 'ID: impurity, permutation',
          value: run ? `${formatNumber(run.impurity[id])}, ${formatNumber(run.permutation[id])}` : '…',
        },
        { label: 'ID distinct values in training', value: run ? String(run.distinct) : '…' },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 320}
          narrowAspect={1.2}
          build={buildError}
          overlay={
            <DraggableLine
              colour={t.tab4}
              axis="x"
              value={shownB}
              onChange={(v) => set({ b: Math.max(1, Math.round(v)) })}
              min={1}
              max={trees}
              step={1}
              label="trees $B$"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 320} narrowAspect={1.2} build={buildImportance} />
      </div>
    </FigureFrame>
  )
}
