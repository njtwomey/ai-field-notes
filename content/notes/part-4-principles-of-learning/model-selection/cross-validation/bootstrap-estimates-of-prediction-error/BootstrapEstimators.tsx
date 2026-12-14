import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines, points, polygons, referenceLines, type Polygon } from 'omai-render/charts'
import { niceRange, type Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, useSettled } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { kNeighboursClassifier, requireVerb } from 'omai-engine/learn'
import { bootstrap632, bootstrap632Algorithm, crossValidate, kFold } from 'omai-engine/learn/model-selection'
import { zeroOneLoss } from 'omai-engine/metrics'
import { Generator, keyFromPath } from 'omai-engine/random'
import { fromStorage } from 'omai-engine/tensor'
import { runAlgorithm } from 'omai-engine/trace'

const TEST = 4000
const FOLDS = 10
const ESTIMATES = ['training error', 'leave-one-out bootstrap', '.632', '.632+', `${FOLDS}-fold CV`] as const
/** Short names for the bar chart's category axis, from the bottom up: the truth, then the estimates in reverse. */
const ROWS = ['true error', `${FOLDS}-fold CV`, '.632+', '.632', 'LOO boot', 'training']

/**
 * `rows` points in two standard-normal inputs with exactly balanced labels in random order; the class means sit
 * `separation` apart along the first input. With separation 0 the labels carry no information about the inputs.
 */
function draw(path: readonly (string | number)[], rows: number, separation: number) {
  const gen = (part: string) => new Generator(keyFromPath(0, ...path, part))
  const order = gen('labels').permutation(rows).data
  const labels = Float64Array.from(order, (j) => (j < Math.floor(rows / 2) ? 1 : 0))
  const x = Float64Array.from(gen('x').normal([rows, 2]).data)
  for (let i = 0; i < rows; i++) x[2 * i] += labels[i] ? separation / 2 : -separation / 2
  return { x: fromStorage(x, [rows, 2], 'float64'), y: fromStorage(labels, [rows], 'float64') }
}

type Inputs = { neighbours: number; separation: number; n: number; B: number; seed: number }

/** The bootstrap estimates, 10-fold CV and the true error, with the out-of-bag count of each training row. */
function study({ neighbours, separation, n, B, seed }: Inputs) {
  const s = `bootstrap-error/${seed}`
  const data = draw([s, 'train'], n, separation)
  const test = draw(['bootstrap-error', 'test'], TEST, separation)
  const learner = kNeighboursClassifier({ nNeighbors: neighbours, algorithm: 'kd-tree' })
  // Both runs use the same key, so they draw the same B resamples.
  const boot = { nBootstraps: B, key: keyFromPath(0, s, 'boot') }
  const e = bootstrap632(learner, data, { ...boot, plus: true })
  // The out-of-bag count of each row, from the state of the stepped bootstrap.
  const counts = [...runAlgorithm(bootstrap632Algorithm(learner, data, boot), { maxSteps: B }).state.count]
  const cv = crossValidate(learner, data, {
    cv: kFold(FOLDS, { shuffle: true }),
    scoring: 'accuracy',
    key: keyFromPath(0, s, 'cv'),
  })
  const predict = requireVerb(learner.fit(data), 'predict', 'BootstrapEstimators')
  const truth = zeroOneLoss(test.y, predict(test.x)).estimate.value
  // omai returns the .632+ estimate and its weight w = 0.632 / (1 − 0.368 R); the .632 estimate and the relative
  // overfitting rate R follow from the same parts.
  const err632 = 0.368 * e.trainingError + 0.632 * e.outOfBagError
  const relativeOverfitting = (1 - 0.632 / e.weight) / 0.368
  return {
    estimates: [e.trainingError, e.outOfBagError, err632, e.error, 1 - cv.mean.accuracy],
    noInformation: e.noInformationError,
    relativeOverfitting,
    weight: e.weight,
    counts,
    truth,
  }
}

/** Horizontal bars from 0 to each value at the given rows, height 0.6, under one legend name. */
const barsAt = (rows: readonly number[], values: readonly number[], name: string, colour: string, opacity: number) =>
  rows.map((row, i): Polygon => ({
    name,
    colour,
    opacity,
    edges: false,
    points: [
      [0, row - 0.3],
      [values[i] ?? 0, row - 0.3],
      [values[i] ?? 0, row + 0.3],
      [0, row + 0.3],
    ],
  }))

/** The leave-one-out bootstrap, .632 and .632+ estimates for a k-nearest-neighbour classifier, beside the truth. */
export function BootstrapEstimators() {
  const t = useTokens()
  const { values, set } = useParams({ neighbours: 1, separation: 0, n: 50, B: 200, seed: 1 })
  const { neighbours, separation, n, B, seed } = values
  const latest = useMemo<Inputs>(() => ({ neighbours, separation, n, B, seed }), [neighbours, separation, n, B, seed])
  const settled = useSettled(latest)
  const stale = settled !== latest
  const r = useMemo(() => study(settled), [settled])
  const view = useMemo(() => {
    const rows = Array.from({ length: r.counts.length }, (_, i) => i)
    const meanCount = r.counts.reduce((a, c) => a + c, 0) / r.counts.length
    return { rows, meanCount }
  }, [r])
  const opacity = stale ? 0.35 : 0.85
  const buildEstimates = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          polygons([
            ...barsAt([5], [r.estimates[0]], 'training', t.muted, 0.85),
            ...barsAt([4, 3, 2], r.estimates.slice(1, 4), 'bootstrap', t.tab0, opacity),
            ...barsAt([1], [r.estimates[4]], `${FOLDS}-fold CV`, t.tab1, opacity),
            ...barsAt([0], [r.truth], 'truth', t.fg, opacity),
          ]),
          referenceLines({ x: [r.noInformation] }, { colour: t.muted, dash: 'dashed' }),
          // The line's label sits level, left of the line in a band above the top row, clear of the bars.
          points([
            {
              x: [r.noInformation],
              y: [ROWS.length - 0.1],
              labels: ['no information $\\gamma$'],
              labelColour: t.muted,
              labelPosition: 'left',
              symbol: 'none',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'error rate (0–1 loss)', limits: [0, 0.7] },
          y: {
            label: 'estimate',
            limits: [-0.5, ROWS.length + 0.3],
            ticks: { interval: 1 },
            format: (y) => (Number.isInteger(y) ? (ROWS[y] ?? '') : ''),
          },
        },
      ),
    [r, t, opacity],
  )
  const buildCounts = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(view.rows, {
            bins: view.rows.flatMap((i) => [i - 0.4, i + 0.4]),
            weights: r.counts,
            name: '$C_i$',
            colour: t.tab0,
            opacity,
          }),
          // Named in the legend rather than labelled on the line, where the label sat on the bars.
          lines([
            {
              name: `mean ${formatNumber(view.meanCount)}`,
              x: [-0.5, r.counts.length - 0.5],
              y: [view.meanCount, view.meanCount],
              colour: t.fg,
              dash: 'dashed',
              width: 1,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'training row i', limits: [-0.5, r.counts.length - 0.5] },
          y: {
            label: 'samples leaving row $i$ out, $C_i$',
            limits: [0, niceRange([0, Math.max(1, ...r.counts) * 1.05])[1]],
          },
        },
      ),
    [r, view, t, opacity],
  )
  return (
    <FigureFrame
      readouts={[
        ...ESTIMATES.map((label, i) => ({ label, value: formatNumber(r.estimates[i]) })).map((r) => ({
          ...r,
          group: 'estimates',
        })),
        { label: 'true error', value: formatNumber(r.truth), group: 'estimates' },
        { label: 'no-information rate $\\gamma$', value: formatNumber(r.noInformation), group: '.632+ ingredients' },
        { label: 'relative overfitting $R$', value: formatNumber(r.relativeOverfitting), group: '.632+ ingredients' },
        { label: '.632+ weight $w$', value: formatNumber(r.weight), group: '.632+ ingredients' },
      ]}
      width="fill"
      height="auto"
      title="Bootstrap estimates of prediction error"
      controls={
        <>
          <NumberField
            label="neighbours $k$"
            value={neighbours}
            onChange={(x) => set({ neighbours: x })}
            min={1}
            max={15}
            integer
            ladder={[1, 3, 5, 9]}
          />
          <NumberField
            label="class separation"
            value={separation}
            onChange={(x) => set({ separation: x })}
            min={0}
            max={3}
            step={0.1}
          />
          <NumberField
            label="training rows $n$"
            value={n}
            onChange={(x) => set({ n: x })}
            min={20}
            max={200}
            integer
            ladder={[30, 50, 100, 200]}
          />
          <NumberField
            label="bootstrap samples $B$"
            value={B}
            onChange={(x) => set({ B: x })}
            min={20}
            max={1000}
            integer
            ladder={[50, 100, 200, 500]}
          />
          <NumberField
            label="data set (seed)"
            value={seed}
            onChange={(x) => set({ seed: x })}
            min={1}
            max={999}
            integer
            ladder={[1, 2, 3, 4]}
          />
        </>
      }
      caption={`A $k$-nearest-neighbour classifier on $n$ points in two dimensions, half of each class, whose class means sit a set distance apart along the first input; at separation 0 the labels are pure noise. Left: the training error (grey), the leave-one-out bootstrap (LOO boot), the .632 and .632+ estimates from $B$ bootstrap samples (blue), and ${FOLDS}-fold cross-validation (orange), against the true error of the classifier fitted to all $n$ points (bottom bar, ink, measured on ${TEST} fresh points) and the no-information rate $\\gamma$ (grey dashed line). Right: how many of the $B$ samples leave out each training point, $C_i$ (blue bars), with their mean (ink dashed), close to $0.368B$. The defaults, one neighbour on pure noise, are the worked example: the training error is 0, the .632 estimate is far too low, and .632+ moves almost all its weight onto the leave-one-out bootstrap. Raise $k$ or the separation to see the relative overfitting rate fall and the .632+ weight return towards 0.632.`}
    >
      <div className="flex flex-col gap-3">
        <div className="grid gap-4 md:grid-cols-2">
          <ResponsiveChart className="min-w-0" aspect={720 / 300} narrowAspect={360 / 300} build={buildEstimates} />
          <ResponsiveChart className="min-w-0" aspect={720 / 300} narrowAspect={360 / 300} build={buildCounts} />
        </div>
      </div>
    </FigureFrame>
  )
}
