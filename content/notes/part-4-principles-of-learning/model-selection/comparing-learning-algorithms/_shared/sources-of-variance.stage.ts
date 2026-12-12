import { binomial } from 'omai-engine/dists'
import { randomForestClassifier } from 'omai-engine/ensembles'
import { shuffleSplit } from 'omai-engine/learn/model-selection'
import { accuracyScore } from 'omai-engine/metrics'
import { keyFromPath, normal, split as splitKey, type Key } from 'omai-engine/random'
import { quantile } from 'omai-engine/stats'
import { item, std, toFlat, type Tensor } from 'omai-engine/tensor'

/**
 * The benchmark study of the sources-of-variance figure: one data set re-run with a new forest seed, a new train–test
 * split, or both, beside the forest's expected accuracy on the population. Run in the stage worker.
 */

const P = 5
const TEST_FRACTION = 1 / 3
type Rows = { x: number[][]; y: number[] }
const ROOT = 'comparing/sources-of-variance'

/** n rows: five standard-normal inputs, class 1 when the radius in the first two plus noise exceeds its median. */
function draw(k: Key, n: number): Rows {
  const [kx, ke] = splitKey(k, 2)
  const x = toFlat(normal(kx, [n, P]))
  const e = toFlat(normal(ke, [n]))
  const y = Array.from({ length: n }, (_, i) => (Math.hypot(x[P * i], x[P * i + 1]) + 0.3 * e[i] > 1.1774 ? 1 : 0))
  return { x: Array.from({ length: n }, (_, i) => x.slice(P * i, P * i + P)), y }
}

/** The rows of a data set at the given indices. */
const takeRows = (d: Rows, idx: Int32Array): Rows => ({
  x: Array.from(idx, (i) => d.x[i]),
  y: Array.from(idx, (i) => d.y[i]),
})

/** The study's design: rows, trees, runs per source, and the training sets and fresh rows of the truth. */
export interface SourcesInput {
  n: number
  trees: number
  runs: number
  truthSets: number
  fresh: number
}

/** The accuracies of each source's runs, the truth, and the spreads the readouts report. */
export interface Sources {
  series: number[][]
  truth: number
  testSize: number
  sds: number[]
  gap95: number
  binomial: number
}

/** Run the study: about 3 s of forest fits at the defaults. */
export function sourcesOfVariance({ n, trees, runs, truthSets, fresh: freshRows }: SourcesInput): Sources {
  const data = draw(keyFromPath(0, ROOT, 'benchmark'), n)
  const forest = randomForestClassifier({ nEstimators: trees, maxFeatures: 'sqrt' })
  const split = shuffleSplit(1, { testSize: TEST_FRACTION })
  const accuracy = (test: Rows, model: { predict: (x: number[][]) => Tensor }) =>
    accuracyScore(test.y, model.predict(test.x)).estimate.value
  const run = (splitPart: string | number, seedPart: string | number) => {
    const [sp] = split.split({ n }, keyFromPath(0, ROOT, 'split', splitPart))
    const model = forest.fit(takeRows(data, sp.train), { key: keyFromPath(0, ROOT, 'seed', seedPart) })
    return accuracy(takeRows(data, sp.test), model)
  }
  const series = [
    Array.from({ length: runs }, (_, r) => run('fixed', r)),
    Array.from({ length: runs }, (_, r) => run(r, 'fixed')),
    Array.from({ length: runs }, (_, r) => run(`both-${r}`, `both-${r}`)),
  ]
  // The estimand: the forest's expected accuracy when trained on as many rows as a split gives it.
  const fresh = draw(keyFromPath(0, ROOT, 'fresh'), freshRows)
  const trainSize = n - Math.ceil(n * TEST_FRACTION)
  let truth = 0
  for (let r = 0; r < truthSets; r++) {
    const model = forest.fit(draw(keyFromPath(0, ROOT, 'population', r), trainSize), {
      key: keyFromPath(0, ROOT, 'truth', r),
    })
    truth += accuracy(fresh, model) / truthSets
  }
  const testSize = Math.ceil(n * TEST_FRACTION)
  const sds = series.map((s) => item(std(s, undefined, { ddof: 1 })))
  const both = series[2]
  const gaps: number[] = []
  for (let i = 0; i < both.length; i++) for (let j = i + 1; j < both.length; j++) gaps.push(Math.abs(both[i] - both[j]))
  const mean = both.reduce((a, v) => a + v, 0) / both.length
  const binomialSd = item(binomial(testSize, mean).stddev()) / testSize
  return { series, truth, testSize, sds, gap95: quantile(gaps, 0.95), binomial: binomialSd }
}
