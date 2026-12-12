/**
 * The study behind the OpenSetContamination figure: two known classes on the line, a few labels per class, and an
 * unlabelled set in which a share ρ of the points comes from a third class that no label covers. Semi-supervised EM
 * with one Gaussian per known class is run on all unlabelled points, or only on those that a Gaussian novelty filter
 * fitted to the labelled points keeps. Errors are exact, on the two known classes.
 */
import { chi2 } from 'omai-engine/dists'
import { cdist } from 'omai-engine/numerics/geometry'
import { mean, min, take, toFlat } from 'omai-engine/tensor'
import { drawLineSample, drawMixture, ruleError, type LineMixtureProblem } from '../_shared/line-mixtures'
import { lineRule, semiSupervisedEm } from '../_shared/semi-supervised-em'

/** The known problem: classes at ∓1.2 with standard deviation 0.6, equal priors. */
export const KNOWN: LineMixtureProblem = { classes: [[[1, -1.2, 0.6]], [[1, 1.2, 0.6]]] }
export const UNSEEN_SD = 0.5
export const UNLABELLED = 300
export const REPEATS = 8
export const RHOS = [0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9]
const MAX_STEPS = 300

/** One sample: m labels per known class, (1 − ρ)·U unlabelled known points and ρ·U unseen points. */
export function drawOpenSetSample(seed: number, repeat: number, perClass: number, rho: number, unseenMean: number) {
  const path = [seed, 'repeat', repeat]
  const unseen = Math.round(rho * UNLABELLED)
  const base = drawLineSample(KNOWN, path, perClass, UNLABELLED - unseen)
  const extra = drawMixture([[1, unseenMean, UNSEEN_SD]], [...path, 'unseen'], unseen)
  return {
    x: [...base.x, ...extra],
    labels: [...base.labels, ...extra.map(() => -1)],
    isUnseen: [...base.x.map(() => false), ...extra.map(() => true)],
  }
}

type Sample = ReturnType<typeof drawOpenSetSample>

/**
 * Gaussian novelty scores from the labelled class means and a pooled spherical variance: each row's squared distance
 * to the nearest class mean over the variance, and its chi-squared p-value with d degrees of freedom.
 */
export function gaussianNoveltyScores(
  x: readonly (readonly number[])[],
  labels: readonly number[],
  classes: number,
  varianceFloor = 1e-6,
): { score: number[]; pValue: number[] } {
  const d = x[0]?.length ?? 1
  const rows = x as number[][]
  const byClass = Array.from({ length: classes }, (_, k) => labels.flatMap((c, i) => (c === k ? [i] : [])))
  const means = byClass.map((idx) => toFlat(mean(take(rows, idx, 0), 0)))
  const labelled = byClass.reduce((a, idx) => a + idx.length, 0)
  // The pooled within-class variance per coordinate, on n − K degrees of freedom.
  const within = byClass.reduce(
    (acc, idx, k) =>
      acc +
      toFlat(
        cdist(
          idx.map((i) => rows[i]),
          [means[k]],
          'sqeuclidean',
        ),
      ).reduce((a, v) => a + v, 0),
    0,
  )
  const variance = Math.max(varianceFloor, within / (d * (labelled - classes)))
  const score = toFlat(min(cdist(rows, means, 'sqeuclidean'), 1)).map((v) => v / variance)
  return { score, pValue: toFlat(chi2(d).sf(score)) }
}

/** Which points the novelty filter keeps: every labelled point and the unlabelled points with p-value at least α. */
export function noveltyKeep(sample: Sample, alpha: number): boolean[] {
  const p = gaussianNoveltyScores(
    sample.x.map((v) => [v]),
    sample.labels,
    2,
  ).pValue
  return sample.x.map((_, i) => sample.labels[i] >= 0 || p[i] >= alpha)
}

/** Semi-supervised EM on the kept points (all points without a mask); λ = 0 gives the labels-only fit. */
export function fitEm(sample: Sample, keep: readonly boolean[] | null, lambda = 1): ReturnType<typeof lineRule> {
  const idx = sample.x.map((_, i) => i).filter((i) => (keep ? keep[i] : true))
  const states = semiSupervisedEm(
    { x: idx.map((i) => [sample.x[i]]), labels: idx.map((i) => sample.labels[i]), classes: 2 },
    { unlabelledWeight: lambda, varianceFloor: 0.01, tolerance: 1e-7 },
    MAX_STEPS,
  )
  return lineRule(states[states.length - 1])
}

/** Mean exact error over repeats for each contamination share: labels only, all unlabelled, filtered unlabelled. */
export function contaminationCurve(seed: number, perClass: number, alpha: number, unseenMean: number) {
  return RHOS.map((rho) => {
    const sums = { supervised: 0, plain: 0, filtered: 0, unseenRemoved: 0, knownRemoved: 0 }
    for (let r = 0; r < REPEATS; r++) {
      const sample = drawOpenSetSample(seed, r, perClass, rho, unseenMean)
      const keep = noveltyKeep(sample, alpha)
      sums.supervised += ruleError(KNOWN, fitEm(sample, null, 0))
      sums.plain += ruleError(KNOWN, fitEm(sample, null))
      sums.filtered += ruleError(KNOWN, fitEm(sample, keep))
      const unseen = sample.isUnseen.filter(Boolean).length
      const knownUnlabelled = sample.x.filter((_, i) => !sample.isUnseen[i] && sample.labels[i] < 0).length
      sums.unseenRemoved += unseen > 0 ? keep.filter((k, i) => !k && sample.isUnseen[i]).length / unseen : 0
      sums.knownRemoved += keep.filter((k, i) => !k && !sample.isUnseen[i]).length / Math.max(1, knownUnlabelled)
    }
    return {
      rho,
      supervised: sums.supervised / REPEATS,
      plain: sums.plain / REPEATS,
      filtered: sums.filtered / REPEATS,
      unseenRemoved: sums.unseenRemoved / REPEATS,
      knownRemoved: sums.knownRemoved / REPEATS,
    }
  })
}
