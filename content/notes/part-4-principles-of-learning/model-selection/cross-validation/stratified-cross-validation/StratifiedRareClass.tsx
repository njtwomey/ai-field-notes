import { useCallback, useMemo } from 'react'
import { cartesian, histogram, referenceLines } from 'omai-render/charts'
import { extentOf, padRange, type Figure } from 'omai-render/figure'
import {
  Choice,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  useSettled,
} from 'omai-render/react'
import { defineEstimator, makeScorer, requireVerb, rowsOf, type LearnData } from 'omai-engine/learn'
import { crossValidate, kFold, splitIndices, stratifiedKFold } from 'omai-engine/learn/model-selection'
import { linearModel } from 'omai-engine/linear'
import { recallScore, zeroOneLoss } from 'omai-engine/metrics'
import { keyFromPath } from 'omai-engine/random'
import { std } from 'omai-engine/stats'
import { fromStorage, toFlat, type TensorLike } from 'omai-engine/tensor'
import { fmt } from '../_shared/figure'
import { FoldGrid } from '../_shared/FoldGrid'
import { twoGaussians, type TwoClasses } from '../_shared/problems'

const PARTITIONS = 100
const SEPARATION = 2.5
type Metric = 'recall' | 'error'
const METRICS: { value: Metric; label: string }[] = [
  { value: 'recall', label: 'recall of the rare class' },
  { value: 'error', label: 'error rate' },
]
type Shown = 'plain' | 'stratified'
const SHOWN: { value: Shown; label: string }[] = [
  { value: 'plain', label: 'shuffled k-fold' },
  { value: 'stratified', label: 'stratified k-fold' },
]
/** The L2 penalty of the logistic regression on the summed log loss. */
const L2 = 0.1

/** The logistic regression of `logistic`, whose penalty omai scales per sample: alpha = L2 / n for n rows. */
const binomial = (alpha: number) => linearModel({ family: 'binomial', alpha })

/**
 * Logistic regression with penalty `L2` on the summed log loss as a classifier: omai's binomial `linearModel`
 * predicts the probability of class 1, and this labels a row 1 when that probability exceeds one half.
 */
const logistic = defineEstimator(
  {
    name: 'logistic-classifier',
    kind: 'classifier',
    fit: (data: LearnData, _h, options) =>
      binomial(L2 / rowsOf(data.x)).fit(data, { ...options, explain: false }).params,
    methods: (params) => {
      const probability = requireVerb(binomial(L2).revive(params), 'predict', 'logistic')
      const predict = (x: TensorLike) => {
        const p = toFlat(probability(x))
        return fromStorage(
          Float64Array.from(p, (v) => (v > 0.5 ? 1 : 0)),
          [p.length],
          'float64',
        )
      }
      return { predict, classes: [0, 1], nFeaturesIn: 2 }
    },
  },
  {},
)

/** Recall of the rare class (label 1); NaN for a test fold without one, as no recall is defined there. */
const recallScorer = makeScorer(recallScore, { name: 'recall', metricOptions: { posLabel: 1, zeroDivision: NaN } })
const errorScorer = makeScorer(zeroOneLoss, { name: 'error' })

type Inputs = { data: TwoClasses; prevalence: number; k: number }

/** The true recall and error of the model fitted to all n points, and the CV estimates over many partitions. */
function study({ data, prevalence, k }: Inputs) {
  const fresh = twoGaussians(['stratified', 'fresh'], 5000, SEPARATION, prevalence)
  const predicted = requireVerb(logistic.fit(data), 'predict', 'StratifiedRareClass')(fresh.x)
  const truth = {
    recall: recallScore(fresh.y, predicted, { posLabel: 1, zeroDivision: NaN }).estimate.value,
    error: zeroOneLoss(fresh.y, predicted).estimate.value,
  }
  const estimates = (stratify: boolean) => {
    const out = { recall: [] as number[], error: [] as number[] }
    for (let p = 0; p < PARTITIONS; p++) {
      const cv = crossValidate(logistic, data, {
        cv: stratify ? stratifiedKFold(k, { shuffle: true }) : kFold(k, { shuffle: true }),
        scoring: [errorScorer, recallScorer],
        key: keyFromPath(0, 'stratified/partitions', p),
      })
      out.recall.push(cv.mean.recall)
      out.error.push(cv.mean.error)
    }
    return out
  }
  return { truth, plain: estimates(false), stratified: estimates(true) }
}

const sd = (a: number[]) => (a.length > 1 ? std(a, { ddof: 1 }) : NaN)

/**
 * Plain and stratified K-fold cross-validation of a logistic regression on data with a rare class: the folds of one
 * partition, and the estimates over many partitions beside the true value.
 */
export function StratifiedRareClass() {
  const t = useTokens()
  const { values, set } = useParams({
    prevalence: 0.1,
    n: 100,
    k: 5,
    metric: 'recall' as Metric,
    shown: 'plain' as Shown,
  })
  const { prevalence, n, k, metric, shown } = values
  // Two Gaussian classes, the rarer one (label 1) making up the share `prevalence`.
  const data = useMemo(() => twoGaussians(['stratified', 'data'], n, SEPARATION, prevalence), [n, prevalence])
  const labels = data.y
  const latest = useMemo<Inputs>(() => ({ data, prevalence, k }), [data, prevalence, k])
  const settled = useSettled(latest)
  const stale = settled !== latest
  const v = useMemo(() => study(settled), [settled])
  const plain = v.plain[metric].filter(Number.isFinite)
  const strat = v.stratified[metric].filter(Number.isFinite)
  const both = [...plain, ...strat]
  const binRange: [number, number] = both.length > 0 ? [Math.min(...both), Math.max(...both) + 1e-9] : [0, 1]
  const undefinedShare = 1 - plain.length / PARTITIONS
  const splits = useMemo(() => {
    const splitter = shown === 'stratified' ? stratifiedKFold(k, { shuffle: true }) : kFold(k, { shuffle: true })
    return splitIndices(splitter, { n: labels.length, y: labels }, keyFromPath(0, 'stratified/drawn'))
  }, [shown, k, labels])
  const positives = splits.map((s) => Array.from(s.test).filter((i) => labels[i] === 1).length)
  const xRange = useHeldRange(
    padRange(extentOf([...both, v.truth[metric]]) ?? [0, 1], 0.05),
    `${metric}/${settled.data.y.length}/${settled.prevalence}/${settled.k}`,
  )
  const opacity = stale ? 0.2 : 0.45
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(plain.length > 0
            ? [
                histogram(plain, {
                  bins: 20,
                  range: binRange,
                  density: true,
                  name: 'plain k-fold',
                  colour: t.tab0,
                  opacity,
                }),
              ]
            : []),
          ...(strat.length > 0
            ? [
                histogram(strat, {
                  bins: 20,
                  range: binRange,
                  density: true,
                  name: 'stratified k-fold',
                  colour: t.tab1,
                  opacity,
                }),
              ]
            : []),
          referenceLines({ x: [{ value: v.truth[metric], label: 'true value' }] }, { colour: t.fg }),
        ],
        {
          figure: fig,
          title: `estimates over ${PARTITIONS} partitions of the same data`,
          x: { label: metric === 'recall' ? 'estimated recall' : 'estimated error rate', limits: xRange },
          y: { label: 'partitions (density)' },
        },
      ),
    [plain, strat, binRange, v, metric, xRange, t, opacity],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Stratified folds and a rare class"
      controls={
        <>
          <NumberField
            label="share of the rare class"
            value={prevalence}
            onChange={(x) => set({ prevalence: x })}
            min={0.02}
            max={0.5}
            step={0.01}
            slider={false}
          />
          <NumberField
            label="data points n"
            value={n}
            onChange={(x) => set({ n: x })}
            min={40}
            max={400}
            integer
            ladder={[60, 100, 200]}
            slider={false}
          />
          <NumberField
            label="folds K"
            value={k}
            onChange={(x) => set({ k: x })}
            min={2}
            max={10}
            integer
            ladder={[3, 5, 10]}
            slider={false}
          />
          <Choice label="metric" value={metric} options={METRICS} onChange={(m) => set({ metric: m })} />
          <Choice label="folds drawn" value={shown} options={SHOWN} onChange={(s) => set({ shown: s })} />
        </>
      }
      readouts={[
        { label: 'rare points per test fold (drawn partition)', value: positives.join(', ') },
        { label: 'plain partitions with an undefined estimate', value: `${Math.round(100 * undefinedShare)}%` },
        { label: 'spread, plain / stratified (sd)', value: `${fmt(sd(plain))} / ${fmt(sd(strat))}` },
        { label: 'true value', value: fmt(v.truth[metric]) },
      ]}
      caption={`n points from two Gaussian classes, the rarer one (label 1) making up the chosen share, classified by logistic regression. Top: the folds of one partition, plain or stratified, with each row's label underneath; stratified folds deal the rare class out evenly. Bottom: the cross-validation estimate (the mean of the K per-fold values) over ${PARTITIONS} random partitions of these same data, plain and stratified, beside the true value for the model fitted to all n points (ink line, measured on 5,000 fresh points). With a rare class, plain folds often hold no rare points at all; recall is then undefined for that fold, and the whole estimate with it, so those partitions are missing from the plain histogram. Stratification also narrows the spread of the estimate.`}
    >
      <div className="flex flex-col gap-2">
        <FoldGrid
          splits={splits}
          n={n}
          title={shown === 'stratified' ? 'stratified folds' : 'shuffled folds'}
          rowLabel="fold"
          strip={{ values: labels, names: ['common class', 'rare class'], title: 'label' }}
        />
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
      </div>
    </FigureFrame>
  )
}
