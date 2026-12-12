import {
  adjustedMutualInfoScore,
  adjustedRandScore,
  fowlkesMallowsScore,
  homogeneityCompletenessVMeasure,
  mutualInfoScore,
  normalizedMutualInfoScore,
  randScore,
} from 'omai-engine/metrics'
/**
 * Scores comparing two partitions of the same n items: pair counting (Rand, adjusted Rand, Fowlkes–Mallows) and
 * information theory (mutual information, NMI, AMI, homogeneity, completeness, V-measure). Natural logarithms throughout,
 * matching scikit-learn.
 */

export type Scores = {
  rand: number
  ari: number
  fmi: number
  mi: number
  nmi: number
  ami: number
  homogeneity: number
  completeness: number
  vMeasure: number
}

type Table = { cells: number[][]; rows: number[]; cols: number[]; n: number }

/** Contingency table: rows are the true classes, columns the predicted clusters. */
export function contingency(truth: number[], pred: number[]): Table {
  const ti = [...new Set(truth)]
  const pi = [...new Set(pred)]
  const cells = ti.map(() => pi.map(() => 0))
  truth.forEach((t, k) => cells[ti.indexOf(t)][pi.indexOf(pred[k])]++)
  return {
    cells,
    rows: cells.map((r) => r.reduce((a, b) => a + b, 0)),
    cols: pi.map((_, j) => cells.reduce((a, r) => a + r[j], 0)),
    n: truth.length,
  }
}

/** Every score of two labellings, from omai's clustering metrics (scikit-learn's definitions, arithmetic means). */
export function scores(truth: number[], pred: number[]): Scores {
  const { homogeneity, completeness, vMeasure } = homogeneityCompletenessVMeasure(truth, pred)
  return {
    rand: randScore(truth, pred).estimate.value,
    ari: adjustedRandScore(truth, pred).estimate.value,
    fmi: fowlkesMallowsScore(truth, pred).estimate.value,
    mi: mutualInfoScore(truth, pred).estimate.value,
    nmi: normalizedMutualInfoScore(truth, pred).estimate.value,
    ami: adjustedMutualInfoScore(truth, pred).estimate.value,
    homogeneity,
    completeness,
    vMeasure,
  }
}
