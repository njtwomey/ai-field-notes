/**
 * The target-statistics study of the ordered-boosting figure: a binary target with one numeric feature, one informative
 * categorical feature and one pure-noise categorical feature of growing cardinality, encoded three ways (greedy
 * in-sample means and out-of-fold means from omai's `targetEncoder`, CatBoost's ordered statistics from the stand-in
 * below) and fitted by omai's gradient boosting classifier.
 */
import { gradientBoostingClassifier } from 'omai-engine/ensembles'
import { targetEncoder } from 'omai-engine/learn/preprocessing'
import { binaryCrossEntropy } from 'omai-engine/losses'
import { Generator, type Key, keyFromPath } from 'omai-engine/random'
import { item, toArray, toFlat } from 'omai-engine/tensor'

/**
 * Stand-in for a missing engine function (`orderedTargetStatistics`, see OMAI_ENGINE_GAPS.md): CatBoost's ordered target
 * statistic. Draw a random permutation of the rows; encode each row's category by (sum of the targets of the earlier rows
 * in the permutation with the same category + weight × prior) / (their count + weight). No row's encoding uses its own
 * target.
 */
export function orderedTargetStatistics(
  codes: readonly number[],
  y: readonly number[],
  options: { prior: number; weight: number; key: Key },
): number[] {
  const u = toFlat(new Generator(options.key).uniform([codes.length]))
  const order = codes.map((_, i) => i).sort((i, j) => u[i] - u[j])
  const sum = new Map<number, number>()
  const count = new Map<number, number>()
  const out = new Array<number>(codes.length)
  for (const i of order) {
    const c = codes[i]
    const s = sum.get(c) ?? 0
    const k = count.get(c) ?? 0
    out[i] = (s + options.weight * options.prior) / (k + options.weight)
    sum.set(c, s + y[i])
    count.set(c, k + 1)
  }
  return out
}

/** Cardinalities of the noise feature the study sweeps. */
export const CARDINALITIES = [2, 5, 10, 30, 100, 300, 1000]
/** The encodings compared, and the baseline that leaves the noise feature out. */
export const SCHEMES = ['greedy', 'out-of-fold', 'ordered'] as const
export type Scheme = (typeof SCHEMES)[number]

export type CatRows = { x: number[]; a: number[]; b: number[]; y: number[] }

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z))

/**
 * n rows: x standard normal; a uniform on 8 levels with effects effectA; b uniform on K levels, independent of
 * everything; y = 1 with probability σ(x + effectA[a]).
 */
export function categoricalRows(n: number, K: number, effectA: readonly number[], seed: number, part: number): CatRows {
  const g = new Generator(keyFromPath(seed, part))
  const ua = toFlat(g.uniform([n]))
  const ub = toFlat(g.uniform([n]))
  const uy = toFlat(g.uniform([n]))
  const x = toFlat(g.normal([n]))
  const a = Array.from(ua, (v) => Math.floor(v * effectA.length))
  const b = Array.from(ub, (v) => Math.floor(v * K))
  const y = a.map((level, i) => (uy[i] < sigmoid(x[i] + effectA[level]) ? 1 : 0))
  return { x: Array.from(x), a, b, y }
}

export type OrderedInput = { n: number; rounds: number; seed: number }

export type SchemeRun = {
  trainLoss: number
  testLoss: number
  /** The model's impurity importance of the noise feature (the three features' importances sum to one). */
  noiseImportance: number
  /** The noise feature's encoding of each training row. */
  trainCode: number[]
}

export type OrderedResult = {
  /** runs[k][s]: cardinality CARDINALITIES[k], scheme SCHEMES[s]. */
  runs: SchemeRun[][]
  /** Test log loss of the same model without the noise feature, per cardinality. */
  baseline: number[]
  /** The training labels, per cardinality. */
  trainY: number[][]
  /** The noise feature's encoding of the test rows (the full-training shrunk mean), per cardinality. */
  testCode: number[][]
}

/**
 * For each cardinality K of the noise feature: encode both categorical features by each scheme (smoothing weight 1
 * towards the training mean), fit omai's gradient boosting classifier (depth-3 trees, learning rate 0.1) on x and the two
 * encodings, and score log loss on the training rows and on 3000 test rows encoded with the full-training means.
 */
export function orderedStudy(input: OrderedInput, progress: (f: number) => void = () => {}): OrderedResult {
  const effects = Array.from(toFlat(new Generator(keyFromPath(input.seed, 70)).normal([8])), (v) => 1.2 * v)
  const out: OrderedResult = { runs: [], baseline: [], trainY: [], testCode: [] }
  const fit = (x: number[][], y: number[], k: number) =>
    gradientBoostingClassifier({ nEstimators: input.rounds, maxDepth: 3, learningRate: 0.1 }).fit(
      { x, y },
      { key: keyFromPath(input.seed, 73, k) },
    )
  const proba = (m: ReturnType<typeof fit>, x: number[][]) => {
    if (m.predictProba === undefined) throw new Error('the classifier has no predictProba')
    return (toArray(m.predictProba(x)) as number[][]).map((r) => r[1])
  }
  const logLoss = (y: number[], p: number[]) => item(binaryCrossEntropy(p, y))
  CARDINALITIES.forEach((K, k) => {
    const train = categoricalRows(input.n, K, effects, input.seed, 71 + 10 * k)
    const test = categoricalRows(3000, K, effects, input.seed, 72 + 10 * k)
    const prior = train.y.reduce((s, v) => s + v, 0) / train.y.length
    const encoder = (col: number[], j: number) =>
      targetEncoder({ smooth: 1, targetType: 'binary' }).fit(
        { x: col.map((c) => [c]), y: train.y },
        { key: keyFromPath(input.seed, 74, k, j) },
      )
    const encA = encoder(train.a, 0)
    const encB = encoder(train.b, 1)
    const testA = toFlat(encA.transform(test.a.map((c) => [c])))
    const testB = toFlat(encB.transform(test.b.map((c) => [c])))
    const trainCodes = (scheme: Scheme, col: number[], enc: typeof encA, j: number): number[] => {
      if (scheme === 'greedy') return toFlat(enc.transform(col.map((c) => [c])))
      if (scheme === 'out-of-fold') return enc.params.crossFitted.map((r) => r[0])
      return orderedTargetStatistics(col, train.y, { prior, weight: 1, key: keyFromPath(input.seed, 75, k, j) })
    }
    const testX = test.x.map((v, i) => [v, testA[i], testB[i]])
    const runs = SCHEMES.map((scheme): SchemeRun => {
      const ca = trainCodes(scheme, train.a, encA, 0)
      const cb = trainCodes(scheme, train.b, encB, 1)
      const trainX = train.x.map((v, i) => [v, ca[i], cb[i]])
      const model = fit(trainX, train.y, k)
      return {
        trainLoss: logLoss(train.y, proba(model, trainX)),
        testLoss: logLoss(test.y, proba(model, testX)),
        noiseImportance: model.featureImportances[2] ?? 0,
        trainCode: cb,
      }
    })
    const ca = trainCodes('out-of-fold', train.a, encA, 0)
    const base = fit(
      train.x.map((v, i) => [v, ca[i]]),
      train.y,
      k,
    )
    out.runs.push(runs)
    out.baseline.push(
      logLoss(
        test.y,
        proba(
          base,
          test.x.map((v, i) => [v, testA[i]]),
        ),
      ),
    )
    out.trainY.push(train.y)
    out.testCode.push(Array.from(testB))
    progress((k + 1) / CARDINALITIES.length)
  })
  return out
}
