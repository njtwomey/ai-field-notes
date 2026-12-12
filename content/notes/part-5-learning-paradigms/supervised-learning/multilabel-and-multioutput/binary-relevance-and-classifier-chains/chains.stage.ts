/**
 * Binary relevance against classifier chains in every label order, in the stage worker. Three labels come from
 * `andLabels` (label 3 is the AND of labels 1 and 2 with probability `dependence`); each method uses omai's
 * `multinomial` logistic regression as the binary base: `binaryRelevance`, `classifierChain` with each of the six
 * orders, and `ensembleOfChains` over the six (mean of their probabilities, cut at 0.5). Subset accuracy and Hamming
 * loss (omai `subsetAccuracy`, `hammingLoss`) are measured on 2000 held-out rows at each dependence on a grid.
 */
import { binaryRelevance, ensembleOfChains } from 'omai-engine/learn'
import { multinomial } from 'omai-engine/linear'
import { hammingLoss, subsetAccuracy } from 'omai-engine/metrics'
import { toArray } from 'omai-engine/tensor'
import { andLabels } from '../_shared/multilabel-data'
import { decide, permutations } from '../_shared/reductions'

export interface ChainInput {
  readonly n: number
  readonly noise: number
  readonly seed: number
}

/** One method's held-out scores along the dependence grid. */
export interface MethodCurve {
  readonly name: string
  /** Where label 3 sits in the chain: 'first', 'middle', 'last', or 'none' for binary relevance and the ensemble. */
  readonly position: 'first' | 'middle' | 'last' | 'none'
  readonly subset: number[]
  readonly hamming: number[]
}

export interface ChainResult {
  readonly input: ChainInput
  readonly dependence: number[]
  readonly methods: MethodCurve[]
}

export const DEPENDENCE = Array.from({ length: 11 }, (_, i) => i / 10)
const N_TEST = 2000
const base = () => multinomial({ alpha: 1e-3 })

/** Fit every method at every dependence on the grid and score it on held-out rows. */
export function chainStudy(input: ChainInput, progress: (fraction: number) => void): ChainResult {
  const { n, noise, seed } = input
  const orders = permutations(3)
  const methods: { name: string; position: MethodCurve['position']; subset: number[]; hamming: number[] }[] = [
    { name: 'binary relevance', position: 'none', subset: [], hamming: [] },
    ...orders.map((o) => ({
      name: o.map((l) => l + 1).join('→'),
      position: (o[0] === 2 ? 'first' : o[2] === 2 ? 'last' : 'middle') as MethodCurve['position'],
      subset: [] as number[],
      hamming: [] as number[],
    })),
    { name: 'ensemble of the six chains', position: 'none', subset: [], hamming: [] },
  ]
  DEPENDENCE.forEach((rho, step) => {
    const train = andLabels(seed, 1, n, rho, noise)
    const test = andLabels(seed, 2, N_TEST, rho, noise)
    const score = (k: number, pred: number[][]) => {
      methods[k].subset.push(subsetAccuracy(test.y, pred).estimate.value)
      methods[k].hamming.push(hammingLoss(test.y, pred).estimate.value)
    }
    score(0, toArray(binaryRelevance(base()).fit(train).predict(test.x)) as number[][])
    const ensemble = ensembleOfChains(base(), { orders }).fit(train)
    ensemble.predictProbaChains(test.x).forEach((p, k) => score(k + 1, decide(toArray(p) as number[][])))
    score(orders.length + 1, toArray(ensemble.predict(test.x)) as number[][])
    progress((step + 1) / DEPENDENCE.length)
  })
  return { input, dependence: DEPENDENCE, methods }
}
