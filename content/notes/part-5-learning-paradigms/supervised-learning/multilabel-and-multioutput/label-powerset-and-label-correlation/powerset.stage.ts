/**
 * Label combinations and label-powerset reductions on scikit-learn-style random multilabel data (omai
 * `makeMultilabelClassification`: Poisson numbers of labels per row, bag-of-words features), in the stage worker.
 * The first part counts the distinct label combinations, and those seen only once, among `n` rows as the number of
 * labels grows. The second fits binary relevance, the label powerset (omai `binaryRelevance`, `labelPowerset`) and
 * RAkEL with every subset size (omai `rakel` on `labelsets`), all over multinomial naive Bayes (omai `naiveBayes`), and
 * scores them on 1000 held-out rows.
 */
import { generate } from 'omai-engine/data'
import { makeMultilabelClassification } from 'omai-engine/datasets'
import { binaryRelevance, labelPowerset, labelsets, naiveBayes, rakel } from 'omai-engine/learn'
import { f1Score, hammingLoss, subsetAccuracy } from 'omai-engine/metrics'
import { key, keyFromPath } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'

export interface PowersetInput {
  /** Training rows. */
  readonly n: number
  /** Labels in the comparison. */
  readonly labels: number
  /** Mean number of labels per row. */
  readonly meanLabels: number
  readonly seed: number
}

/** Held-out scores of one method. */
export interface MethodScore {
  readonly subset: number
  readonly hamming: number
  readonly micro: number
}

export interface PowersetResult {
  readonly input: PowersetInput
  /** Numbers of labels for the counting curves. */
  readonly sizes: number[]
  /** Distinct label combinations among the `n` training rows, per size. */
  readonly distinct: number[]
  /** Combinations that occur in exactly one training row, per size. */
  readonly singletons: number[]
  /** Classes of the label powerset in the comparison, and how many held-out rows carry an unseen combination. */
  readonly classes: number
  readonly unseen: number
  readonly br: MethodScore
  readonly lp: MethodScore
  /** RAkEL with subset sizes 1 to `labels`, `labels` random subsets each. */
  readonly rakel: MethodScore[]
}

export const SIZES = Array.from({ length: 19 }, (_, i) => i + 2)
const N_TEST = 1000
const WORDS = 20
const base = () => naiveBayes({ family: 'multinomial', alpha: 1 })

/** Draw the data, count the combinations and fit the reductions. */
export function powersetStudy(input: PowersetInput, progress: (fraction: number) => void): PowersetResult {
  const { n, labels, meanLabels, seed } = input
  const distinct: number[] = []
  const singletons: number[] = []
  for (const L of SIZES) {
    const d = generate(makeMultilabelClassification, {
      key: keyFromPath(seed, L),
      knobs: { n, nClasses: L, nLabels: Math.min(meanLabels, L), nFeatures: WORDS },
    })
    const counts = new Map<string, number>()
    for (const row of toArray(d.data.y) as number[][]) {
      const k = row.join('')
      counts.set(k, (counts.get(k) ?? 0) + 1)
    }
    distinct.push(counts.size)
    singletons.push([...counts.values()].filter((c) => c === 1).length)
  }
  progress(0.2)

  const d = generate(makeMultilabelClassification, {
    key: keyFromPath(seed, 100 + labels),
    knobs: { n: n + N_TEST, nClasses: labels, nLabels: Math.min(meanLabels, labels), nFeatures: WORDS },
  })
  const x = toArray(d.data.x) as number[][]
  const y = toArray(d.data.y) as number[][]
  const train = { x: x.slice(0, n), y: y.slice(0, n) }
  const test = { x: x.slice(n), y: y.slice(n) }
  const score = (pred: number[][]): MethodScore => ({
    subset: subsetAccuracy(test.y, pred).estimate.value,
    hamming: hammingLoss(test.y, pred).estimate.value,
    micro: f1Score(test.y, pred, { average: 'micro', zeroDivision: 1 }).estimate.value,
  })
  const br = score(toArray(binaryRelevance(base()).fit(train).predict(test.x)) as number[][])
  const lpFit = labelPowerset(base()).fit(train)
  const lp = score(toArray(lpFit.predict(test.x)) as number[][])
  const seen = new Set(train.y.map((r) => r.join('')))
  const unseen = test.y.filter((r) => !seen.has(r.join(''))).length
  progress(0.4)
  const ks: MethodScore[] = []
  for (let k = 1; k <= labels; k++) {
    const model = rakel(base(), { sets: labelsets(labels, k, labels, key(seed * 1000 + k)) }).fit(train)
    ks.push(score(toArray(model.predict(test.x)) as number[][]))
    progress(0.4 + (0.6 * k) / labels)
  }
  return {
    input,
    sizes: SIZES,
    distinct,
    singletons,
    classes: lpFit.params.plan.combinations.length,
    unseen,
    br,
    lp,
    rakel: ks,
  }
}
