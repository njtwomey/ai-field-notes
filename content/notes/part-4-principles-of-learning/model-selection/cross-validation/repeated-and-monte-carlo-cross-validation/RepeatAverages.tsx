import { useCallback, useMemo } from 'react'
import { cartesian, lines, type Curve } from 'omai-render/charts'
import { extentOf, padRange, type Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
  useHeldRange,
  useSettled,
} from 'omai-render/react'
import { kNeighboursClassifier, requireVerb } from 'omai-engine/learn'
import { crossValidate, kFold, repeated, shuffleSplit, type Splitter } from 'omai-engine/learn/model-selection'
import { zeroOneLoss } from 'omai-engine/metrics'
import { keyFromPath } from 'omai-engine/random'
import { mean, std } from 'omai-engine/stats'
import { fmt } from '../_shared/figure'
import { twoGaussians, type TwoClasses } from '../_shared/problems'

const FITS = 500
const STEP = 10
const CHECKPOINTS = Array.from({ length: FITS / STEP }, (_, i) => (i + 1) * STEP)
type Scheme = 'repeated' | 'monte-carlo'
const SCHEMES: { value: Scheme; label: string }[] = [
  { value: 'repeated', label: 'repeated 10-fold' },
  { value: 'monte-carlo', label: 'Monte Carlo, 10% held out' },
]
const SEPARATION = 2

const splitter = (scheme: Scheme): Splitter =>
  scheme === 'repeated' ? repeated(kFold(10, { shuffle: true }), FITS / 10) : shuffleSplit(FITS, { testSize: 0.1 })

type Inputs = { data: TwoClasses; scheme: Scheme; k: number; draws: number }

/** Each analyst's running average of the error rate over the fits, its limit and the true error of the model. */
function study({ data, scheme, k, draws }: Inputs) {
  const model = kNeighboursClassifier({ nNeighbors: k, algorithm: 'kd-tree' })
  const fresh = twoGaussians(['repeat', 'fresh'], 4000, SEPARATION)
  const predict = requireVerb(model.fit(data), 'predict', 'RepeatAverages')
  const trueError = zeroOneLoss(fresh.y, predict(fresh.x)).estimate.value
  const runs: number[][] = []
  const all: number[] = []
  for (let a = 0; a < draws; a++) {
    const cv = crossValidate(model, data, {
      cv: splitter(scheme),
      scoring: 'accuracy',
      key: keyFromPath(0, 'repeat/runs', a),
    })
    // The error rate of each fit: one minus its accuracy.
    const scores = (cv.testScores.accuracy ?? []).map((s) => 1 - s)
    all.push(...scores)
    runs.push(CHECKPOINTS.map((c) => mean(scores.slice(0, c))))
  }
  const first = runs.map((l) => l[0])
  const last = runs.map((l) => l[l.length - 1])
  return {
    runs,
    trueError,
    bayes: data.bayes,
    limit: mean(all),
    sdFirst: draws > 1 ? std(first, { ddof: 1 }) : NaN,
    sdLast: draws > 1 ? std(last, { ddof: 1 }) : NaN,
  }
}

/**
 * Repeated and Monte Carlo cross-validation of a nearest-neighbour classifier on one dataset: several analysts' running
 * averages as the number of fits grows, the value they all converge to, and the true error of the model fitted to the
 * data.
 */
export function RepeatAverages() {
  const t = useTokens()
  const { values, set } = useParams({ scheme: 'repeated' as Scheme, n: 60, k: 5, draws: 6, seed: 1 })
  const { scheme, n, k, draws, seed } = values
  const data = useMemo(() => twoGaussians(['repeat', seed], n, SEPARATION), [n, seed])
  const latest = useMemo<Inputs>(() => ({ data, scheme, k, draws }), [data, scheme, k, draws])
  const settled = useSettled(latest)
  const stale = settled !== latest
  const v = useMemo(() => study(settled), [settled])
  const yRange = useHeldRange(
    padRange(extentOf([...v.runs.flat(), v.limit, v.trueError, v.bayes]) ?? [0, 1], 0.05),
    `${scheme}/${n}/${k}/${seed}`,
  )
  const build = useCallback(
    (fig: Figure) => {
      // The analysts' runs as one curve, broken between runs, so the legend lists them once.
      const runs: Curve = {
        name: "one analyst's running average",
        x: v.runs.flatMap(() => [...CHECKPOINTS, NaN]),
        y: v.runs.flatMap((r) => [...r, NaN]),
        colour: t.tab0,
        width: 1,
        opacity: stale ? 0.2 : 0.45,
      }
      return cartesian(
        [
          lines([
            runs,
            { name: 'average over every run', x: [STEP, FITS], y: [v.limit, v.limit], colour: t.tab1, dash: 'dashed' },
            {
              name: 'true error of the model on these data',
              x: [STEP, FITS],
              y: [v.trueError, v.trueError],
              colour: t.fg,
              dash: 'dashed',
            },
            {
              name: 'Bayes error',
              x: [STEP, FITS],
              y: [v.bayes, v.bayes],
              colour: t.muted,
              dash: 'dashed',
              width: 1,
              opacity: 0.7,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'running averages of the estimate',
          x: { label: 'model fits', scale: 'log', limits: [STEP, FITS], format: (x) => String(Math.round(x)) },
          y: { label: 'estimated error rate', limits: yRange },
        },
      )
    },
    [v, t, stale, yRange],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What repetition averages away"
      controls={
        <>
          <Select label="scheme" value={scheme} options={SCHEMES} onChange={(s) => set({ scheme: s })} />
          <NumberField
            label="data points n"
            value={n}
            onChange={(x) => set({ n: x })}
            min={30}
            max={300}
            integer
            ladder={[40, 60, 120, 240]}
            slider={false}
          />
          <NumberField
            label="neighbours k"
            value={k}
            onChange={(x) => set({ k: x })}
            min={1}
            max={25}
            integer
            ladder={[1, 5, 15]}
            slider={false}
          />
          <NumberField
            label="analysts (independent runs)"
            value={draws}
            onChange={(x) => set({ draws: x })}
            min={1}
            max={20}
            integer
            ladder={[3, 6, 12]}
            slider={false}
          />
          <NumberField
            label="dataset"
            value={seed}
            onChange={(x) => set({ seed: x })}
            min={1}
            max={999}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'spread between analysts after 10 fits (sd)', value: fmt(v.sdFirst) },
        { label: `spread after ${FITS} fits (sd)`, value: fmt(v.sdLast) },
        { label: 'value the runs converge to', value: fmt(v.limit) },
        { label: 'true error of the model on these data', value: fmt(v.trueError) },
      ]}
      caption={`One dataset of n points from two Gaussian classes (Bayes error ${fmt(v.bayes)}, muted dashed), classified by k nearest neighbours. Each thin line is one analyst's estimate of the error rate as the number of model fits grows: 10 fits are one 10-fold cross-validation, 500 are 50 repeats; or, for Monte Carlo cross-validation, one fit per random split holding out 10%. The lines start apart, because one partition gives a noisy estimate, and close in on the same value (dashed, the average over every run), because further partitions of the same data average out the partition noise. That common value is not the true error of the model fitted to these data (ink dashed, measured on 4,000 fresh points): the gap comes from the data, and no amount of repetition removes it. Change the dataset to move the gap.`}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
