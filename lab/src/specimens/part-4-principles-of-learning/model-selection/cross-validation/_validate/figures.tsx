/**
 * Cross-validation on omai-engine (omai-engine/learn/model-selection): the fold assignments of eight splitters with
 * the per-fold test scores of a scaled logistic regression (`crossValidate`), and the optimism of reporting a tuning
 * run's best inner score against nested cross-validation (`gridSearchCV`, `nestedCrossValidation`, in a worker).
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { makePipeline } from 'omai-engine/learn'
import {
  crossValidate,
  groupKFold,
  kFold,
  repeated,
  shuffleSplit,
  slidingWindowSplit,
  type Splitter,
  stratifiedKFold,
  timeSeriesSplit,
} from 'omai-engine/learn/model-selection'
import { standardScaler } from 'omai-engine/learn/preprocessing'
import { multinomial } from 'omai-engine/linear'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { cartesian, heatmap, lines, points, polygons, type Polygon } from 'omai-render/charts'
import { extentOf, type Figure, padRange } from 'omai-render/figure'
import { workerStage } from 'omai-render/producer'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatValue } from '@lab/views/format'
import type { NestedInput, NestedRun } from './nested-study'

type SplitterName =
  | 'k-fold'
  | 'shuffled k-fold'
  | 'repeated k-fold'
  | 'stratified k-fold'
  | 'grouped k-fold'
  | 'shuffle-split'
  | 'expanding window'
  | 'rolling origin'

function makeSplitter(name: SplitterName, k: number, n: number): Splitter {
  switch (name) {
    case 'k-fold':
      return kFold(k)
    case 'shuffled k-fold':
      return kFold(k, { shuffle: true })
    case 'repeated k-fold':
      return repeated(kFold(k, { shuffle: true }), 2)
    case 'stratified k-fold':
      return stratifiedKFold(k, { shuffle: true })
    case 'grouped k-fold':
      return groupKFold(k)
    case 'shuffle-split':
      return shuffleSplit(k, { testSize: 0.2, trainSize: 0.6 })
    case 'expanding window':
      return timeSeriesSplit(k)
    case 'rolling origin': {
      // A training window of half the rows, rolled forward by the test horizon.
      const horizon = Math.max(1, Math.floor(n / (2 * k)))
      return slidingWindowSplit(Math.floor(n / 2), { testSize: horizon, step: horizon })
    }
  }
}

const SPLITTERS: { value: SplitterName; label: string }[] = (
  [
    'k-fold',
    'shuffled k-fold',
    'repeated k-fold',
    'stratified k-fold',
    'grouped k-fold',
    'shuffle-split',
    'expanding window',
    'rolling origin',
  ] as const
).map((value) => ({ value, label: value }))

type MetricName = 'accuracy' | 'log loss'
const METRICS: { value: MetricName; label: string }[] = [
  { value: 'accuracy', label: 'accuracy' },
  { value: 'log loss', label: 'log loss' },
]

/** One rectangle from 0 to the value at x, w wide. */
const bar = (x: number, value: number, w: number, colour: string, name: string): Polygon => ({
  name,
  colour,
  opacity: 0.85,
  edges: false,
  points: [
    [x - w / 2, 0],
    [x + w / 2, 0],
    [x + w / 2, value],
    [x - w / 2, value],
  ],
})

export function SplitterSpecimen() {
  const t = useTokens()
  const { values: s, set } = useParams({
    n: 60,
    name: 'stratified k-fold' as SplitterName,
    k: 5,
    metric: 'accuracy' as MetricName,
  })
  const { n, name, k, metric } = s
  // Imbalanced classes (about one in four positive) and groups of seven consecutive rows.
  const data = useMemo(() => {
    const g = new Generator(keyFromPath(0, 'splitters'))
    const x = toArray(g.normal([n, 2])) as number[][]
    const e = toFlat(g.normal([n]))
    const y = x.map((r, i) => (1.2 * r[0] - 0.6 * r[1] + 0.7 * e[i] > 0.9 ? 1 : 0))
    return { x, y, groups: Array.from({ length: n }, (_, i) => Math.floor(i / 7)) }
  }, [n])
  const result = useMemo(() => {
    try {
      const cv = crossValidate(
        makePipeline(standardScaler(), multinomial({ alpha: 1 / n })),
        { x: data.x, y: data.y },
        {
          cv: makeSplitter(name, k, n),
          scoring: ['accuracy', 'neg_log_loss'],
          groups: data.groups,
          key: keyFromPath(0, 'splitters', 'cv'),
        },
      )
      return { cv, error: '' }
    } catch (e) {
      return { cv: null, error: e instanceof Error ? e.message : String(e) }
    }
  }, [data, name, k, n])
  const positives = data.y.reduce<number>((a, b) => a + b, 0)
  // Scores per fold: accuracy as is, log loss from sklearn's negated scorer.
  const scores = useMemo(() => {
    if (!result.cv) return [] as number[]
    return metric === 'accuracy'
      ? [...(result.cv.testScores.accuracy ?? [])]
      : (result.cv.testScores.neg_log_loss ?? []).map((v) => -v)
  }, [result, metric])
  const mean = result.cv ? (metric === 'accuracy' ? result.cv.mean.accuracy : -result.cv.mean.neg_log_loss) : Number.NaN
  const sd = result.cv ? (metric === 'accuracy' ? result.cv.std.accuracy : result.cv.std.neg_log_loss) : Number.NaN
  const folds = result.cv?.folds.length ?? 0

  // The assignment matrix: one row per fold (fold 1 at the bottom), 0 unused, 1 train, 2 test.
  const assignment = useMemo(() => {
    if (!result.cv) return null
    return result.cv.folds.map((f) => {
      const row = new Array<number>(n).fill(0)
      for (const i of f.train) row[i] = 1
      for (const i of f.test) row[i] = 2
      return row
    })
  }, [result, n])
  const buildMatrix = useCallback(
    (fig: Figure) =>
      cartesian(
        assignment
          ? [
              heatmap(assignment, {
                x: Array.from({ length: n }, (_, i) => i),
                y: assignment.map((_, f) => f + 1),
                smooth: 'cells',
                ramp: [t.axis, t.tab0, t.tab1],
                range: [0, 2],
                colourBar: false,
                cellText: (v, _r, c) => `row ${c}: ${v === 2 ? 'test' : v === 1 ? 'train' : 'unused'}`,
              }),
            ]
          : [],
        {
          figure: fig,
          title: 'train (blue), test (orange), unused (grey)',
          x: { label: 'row', limits: [-0.5, n - 0.5] },
          y: { label: 'fold', limits: [0.5, Math.max(1, folds) + 0.5], format: (v) => v.toFixed(0) },
        },
      ),
    [assignment, n, folds, t],
  )
  const buildScores = useCallback(
    (fig: Figure) => {
      const ends = [0.5, folds + 0.5]
      return cartesian(
        [
          polygons(scores.map((v, f) => bar(f + 1, v, 0.7, t.tab1, metric))),
          lines([
            { name: 'mean', x: ends, y: [mean, mean], colour: t.fg },
            ...(Number.isFinite(sd)
              ? [
                  { name: '± 1 sd', x: ends, y: [mean - sd, mean - sd], colour: t.muted, dash: 'dashed' as const },
                  { x: ends, y: [mean + sd, mean + sd], colour: t.muted, dash: 'dashed' as const },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'fold', limits: ends as [number, number], ticks: { interval: 1 }, format: (v) => v.toFixed(0) },
          y: {
            label: metric,
            limits: [0, Math.max(1e-9, extentOf([...scores, mean + (Number.isFinite(sd) ? sd : 0)])?.[1] ?? 1) * 1.05],
          },
        },
      )
    },
    [scores, mean, sd, folds, metric, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Fold assignments and per-fold scores"
      purpose="A splitter decides which rows each fold trains and tests on; the per-fold test scores, and how much they vary, depend on that choice."
      controls={
        <div className="flex w-full flex-col gap-2">
          <ControlPanel title="1 · data">
            <NumberField label="n rows" value={n} onChange={(v) => set({ n: v })} min={20} max={200} step={1} integer />
          </ControlPanel>
          <ControlPanel title="2 · splitter" columns={3}>
            <Select label="splitter" value={name} options={SPLITTERS} onChange={(v) => set({ name: v })} />
            <NumberField
              label="k (splits)"
              value={k}
              onChange={(v) => set({ k: v })}
              min={2}
              max={10}
              step={1}
              integer
            />
            <Select label="metric" value={metric} options={METRICS} onChange={(v) => set({ metric: v })} />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'positive rows', value: `${positives} of ${n}` },
        { label: 'folds', value: folds },
        { label: `mean ${metric}`, value: formatValue(mean) },
        { label: 'sd over folds', value: formatValue(sd) },
        { label: 'direction', value: metric === 'accuracy' ? 'higher is better' : 'lower is better' },
      ]}
      caption="Each row of the matrix is one split: train (blue), test (orange) or unused (grey). k-fold tests contiguous blocks; stratified k-fold keeps about one positive in four in every test fold; grouped k-fold keeps each block of seven rows together; the time-series splitters (timeSeriesSplit, and a sliding window of half the rows for the rolling origin) never train on rows after the test block. Below, each fold's test score of makePipeline(standardScaler(), multinomial()) from omai-engine crossValidate, with the mean and ± one standard deviation."
    >
      {result.cv ? (
        <div className="flex flex-col gap-1">
          <ResponsiveChart aspect={720 / 160} narrowAspect={2} build={buildMatrix} />
          <ResponsiveChart aspect={720 / 130} narrowAspect={2.2} build={buildScores} />
        </div>
      ) : (
        <p className="text-sm text-muted-foreground">{result.error}</p>
      )}
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------

/** The value, once it has stopped changing for `ms`: the study runs when a control settles. */
function useSettled<T>(value: T, ms = 300): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/** Keep the last finished value while a new one runs. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

const NO_RUNS: NestedRun[] = []

export function NestedOptimismSpecimen() {
  const t = useTokens()
  const { values: s, set } = useParams({ n: 50, features: 30, replicates: 8 })
  const { n, features, replicates } = s
  // Every replicate is a nested 5 × 5 grid search: it runs in a worker once the controls settle.
  const inputs = useMemo<NestedInput>(() => ({ n, features, replicates }), [n, features, replicates])
  const at = useSettled(inputs)
  const stages = useMemo(
    () => [
      workerStage<unknown, NestedRun[]>({
        name: 'nested cross-validation',
        createWorker: () => new Worker(new URL('./nested.worker.ts', import.meta.url), { type: 'module' }),
        input: (): NestedInput => at,
      }),
    ],
    [at],
  )
  const job = useJob<NestedRun[]>({ stages, inputs: [at] })
  const runs = useLastResult(job.phase === 'done' ? job.result : undefined, NO_RUNS)
  const stale = job.phase === 'running' || at !== inputs
  const pts = useMemo(() => {
    const all = runs.flatMap((r) => [r.nestedScore, r.unnestedScore])
    const [lo, hi] = extentOf(all) ?? [0, 1]
    return {
      diag: [lo, hi],
      x: runs.map((r) => r.unnestedScore),
      y: runs.map((r) => r.nestedScore),
      range: padRange([lo, hi], 0.08),
    }
  }, [runs])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'equal estimates', x: pts.diag, y: pts.diag, colour: t.muted, dash: 'dashed' }]),
          points([{ name: 'replicates', x: pts.x, y: pts.y, colour: t.tab0, size: 8, opacity: stale ? 0.5 : 1 }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'unnested MSE (best inner mean)', limits: pts.range },
          y: { label: 'nested MSE (outer folds)', limits: pts.range },
        },
      ),
    [pts, stale, t],
  )
  const optimism = runs.length ? runs.reduce((a, r) => a + r.optimism, 0) / runs.length : Number.NaN
  const chosen = runs[0]?.chosen.map((l) => formatValue(l)).join(', ') ?? '—'
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Nested cross-validation and the optimism of tuning"
      purpose="Reporting the best inner score of a tuning run is optimistic, because the folds that chose λ also score it; nested cross-validation scores the tuning on outer folds it never saw, so its points sit above the diagonal."
      controls={
        <div className="flex w-full flex-col gap-2">
          <ControlPanel title="1 · data" columns={2}>
            <NumberField label="n rows" value={n} onChange={(v) => set({ n: v })} min={25} max={200} step={1} integer />
            <NumberField
              label="features"
              value={features}
              onChange={(v) => set({ features: v })}
              min={3}
              max={60}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · replicates">
            <NumberField
              label="replicate datasets"
              value={replicates}
              onChange={(v) => set({ replicates: v })}
              min={1}
              max={20}
              step={1}
              integer
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'mean optimism (nested − unnested MSE)', value: formatValue(optimism) },
        { label: 'λ chosen per outer fold (replicate 1)', value: chosen },
      ]}
      caption="Ridge regression (omai-engine linearModel, Gaussian family) tuned over λ ∈ {0.01, …, 1000} (alpha = λ/n) by 5-fold gridSearchCV. The unnested estimate is the best inner mean MSE on all the data, which selected λ on the same folds it reports; nestedCrossValidation scores the whole tuning procedure on outer folds it never saw. Points above the diagonal show the unnested estimate's optimism, larger with more features per row."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}
