/**
 * Anchors for a credit model, composed from omai-engine for the anchors figure. The vendored Statlog (German credit)
 * data (omai `germanCredit`, 1000 applicants, 12 attributes) is split at random into 700 training and 300 test rows;
 * a random forest (omai `randomForestClassifier`) is the black box; omai's `anchorsAlgorithm` (beam search over
 * quantile-bin predicates with KL-LUCB sampling) is stepped by `iterate`, one rule length per step, and each step's
 * beam is recorded with its KL confidence bounds (omai `klInverse`, `klInverseLower`) and its coverage.
 *
 * The bins and the confidence level repeat the engine's: quartile bins (by default) from the training rows' linear
 * quantiles (omai `quantile`), the bin of a feature being (lower, upper], and the level log(1.1 d / δ) / n of the first
 * round, which is also how the engine reports `precisionLower`.
 */
import { germanCredit } from 'omai-engine/datasets'
import { randomForestClassifier } from 'omai-engine/ensembles'
import { anchorsAlgorithm } from 'omai-engine/explain'
import { klInverse, klInverseLower } from 'omai-engine/learn'
import { keyFromPath, permutation } from 'omai-engine/random'
import { quantile } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

/** The confidence parameter δ and tolerance ε of the bandit (the anchors paper's values). */
export const ANCHOR_DELTA = 0.05
export const ANCHOR_EPSILON = 0.1
const N_TRAIN = 700

/** Labels of the ordinal codes of the German credit attributes, in the order of the UCI documentation. */
const CODES: Record<string, readonly string[]> = {
  checking: ['< 0 DM', '0 to 200 DM', '≥ 200 DM', 'no account'],
  savings: ['< 100 DM', '100 to 500 DM', '500 to 1000 DM', '≥ 1000 DM', 'none or unknown'],
  employment: ['unemployed', '< 1 year', '1 to 4 years', '4 to 7 years', '≥ 7 years'],
  ownsHome: ['no', 'yes'],
  foreignWorker: ['no', 'yes'],
  female: ['no', 'yes'],
}

/** Display names and units of the German credit attributes. */
const NAMES: Record<string, { name: string; unit?: string }> = {
  checking: { name: 'checking account' },
  duration: { name: 'duration', unit: 'months' },
  amount: { name: 'amount', unit: 'DM' },
  savings: { name: 'savings' },
  employment: { name: 'employed for' },
  installmentRate: { name: 'instalment rate' },
  age: { name: 'age', unit: 'years' },
  existingCredits: { name: 'existing credits' },
  dependents: { name: 'dependants' },
  ownsHome: { name: 'owns home' },
  foreignWorker: { name: 'foreign worker' },
  female: { name: 'female' },
}

/** A predicate of a rule: feature j lies in (lower, upper]. */
export interface Predicate {
  readonly feature: number
  readonly lower: number
  readonly upper: number
}

/** A rule of the beam at one step: its features, the bandit's tally, the KL bounds and the coverage. */
export interface BeamRule {
  readonly rule: number[]
  readonly text: string
  readonly hits: number
  readonly pulls: number
  readonly precision: number
  readonly lower: number
  readonly upper: number
  readonly coverage: number
}

/** One step of the search: the rule length, the beam after it, the samples drawn so far and the anchor if found. */
export interface AnchorStep {
  readonly length: number
  readonly beam: BeamRule[]
  readonly samples: number
  /** The index into `beam` of the anchor accepted at this step, or -1. */
  readonly accepted: number
}

/** The applicant's row, the forest's prediction, the search trace and the final anchor. */
export interface AnchorTrace {
  readonly accuracy: number
  readonly majority: number
  readonly row: number
  readonly values: string[]
  readonly prediction: string
  readonly truth: string
  readonly steps: AnchorStep[]
  /** The anchor (null when no rule reached the threshold), its text, precision and its lower bound and coverage. */
  readonly anchor: { text: string; predicates: string[]; precision: number; lower: number; coverage: number } | null
  readonly samples: number
  /** Test rows the anchor covers, and how many of them the forest gives the applicant's class. */
  readonly testCovered: number
  readonly testAgree: number
}

/** Options of `anchorTrace`. */
export interface AnchorTraceOptions {
  /** Index of the applicant among the 300 test rows. */
  readonly row: number
  readonly threshold: number
  readonly beamSize: number
  readonly bins: number
  readonly trees: number
  readonly seed: number
}

/** A value of a German credit attribute as text. */
export function valueText(feature: string, v: number): string {
  const codes = CODES[feature]
  if (codes) return codes[Math.round(v)] ?? String(v)
  const unit = NAMES[feature]?.unit
  return unit ? `${Math.round(v)} ${unit}` : String(Math.round(v))
}

/** A predicate (lower, upper] on a German credit attribute as text: a set of codes or an interval. */
export function predicateText(feature: string, lower: number, upper: number): string {
  const name = NAMES[feature]?.name ?? feature
  const codes = CODES[feature]
  if (codes) {
    const kept = codes.filter((_, c) => c > lower && c <= upper)
    return kept.length === 1 ? `${name} = ${kept[0]}` : `${name} ∈ {${kept.join(', ')}}`
  }
  const unit = NAMES[feature]?.unit
  const u = unit ? ` ${unit}` : ''
  // Every attribute is integer-valued, so (lower, upper] holds the same rows as (⌊lower⌋, ⌊upper⌋].
  const lo = Math.floor(lower)
  const hi = Math.floor(upper)
  if (!Number.isFinite(lower)) return `${name} ≤ ${hi}${u}`
  if (!Number.isFinite(upper)) return `${name} > ${lo}${u}`
  return `${lo} < ${name} ≤ ${hi}${u}`
}

/**
 * Train the forest on a random split of the German credit data and step the anchor search for one test applicant.
 *
 * @param options The applicant, the precision threshold τ, the beam size, the bins per feature, the trees and the seed.
 * @returns The trace of the search and the anchor.
 */
export function anchorTrace(options: AnchorTraceOptions): AnchorTrace {
  const { row, threshold, beamSize, bins, trees, seed } = options
  const data = germanCredit()
  const names = data.featureNames
  const d = names.length
  const flat = toFlat(data.x)
  const ys = toFlat(data.y)
  const n = ys.length
  const rowOf = (i: number) => flat.slice(i * d, (i + 1) * d)
  const order = toFlat(permutation(keyFromPath(seed, 0), n))
  const trainIdx = order.slice(0, N_TRAIN)
  const testIdx = order.slice(N_TRAIN)
  const train = trainIdx.map(rowOf)
  const test = testIdx.map(rowOf)
  const forest = randomForestClassifier({ nEstimators: trees, maxDepth: 8, minSamplesLeaf: 2 }).fit(
    { x: train, y: trainIdx.map((i) => ys[i] ?? 0) },
    { key: keyFromPath(seed, 1) },
  )
  const predictTest = toFlat(forest.predict(test))
  const truthTest = testIdx.map((i) => ys[i] ?? 0)
  const accuracy = predictTest.filter((v, k) => v === truthTest[k]).length / test.length
  const majority = Math.max(...[0, 1].map((c) => truthTest.filter((v) => v === c).length)) / test.length
  const at = Math.min(Math.max(0, Math.round(row)), test.length - 1)
  const x = test[at] ?? []

  // The bin of x on each feature, as the engine's anchors builds it.
  const levels = Array.from({ length: bins + 1 }, (_, b) => b / bins)
  const bounds = names.map((_, j) => {
    const edges = toFlat(
      quantile(
        train.map((r) => r[j] ?? 0),
        levels,
      ),
    )
    let b = 0
    while (b < bins - 1 && (x[j] ?? 0) > (edges[b + 1] ?? 0)) b++
    return {
      lower: b === 0 ? Number.NEGATIVE_INFINITY : (edges[b] ?? 0),
      upper: b === bins - 1 ? Number.POSITIVE_INFINITY : (edges[b + 1] ?? 0),
    }
  })
  const holds = (r: readonly number[], rule: readonly number[]) =>
    rule.every((j) => (r[j] ?? 0) > (bounds[j]?.lower ?? 0) && (r[j] ?? 0) <= (bounds[j]?.upper ?? 0))
  const coverage = (rule: readonly number[]) => train.filter((r) => holds(r, rule)).length / train.length
  const ruleText = (rule: readonly number[]) =>
    rule.length === 0
      ? '(empty rule)'
      : rule.map((j) => predicateText(names[j] ?? '', bounds[j]?.lower ?? 0, bounds[j]?.upper ?? 0)).join(' and ')
  const level = Math.log((1.1 * d) / ANCHOR_DELTA)
  const describe = (a: { rule: readonly number[]; hits: number; pulls: number }): BeamRule => {
    const p = a.pulls === 0 ? 0 : a.hits / a.pulls
    const c = level / Math.max(a.pulls, 1)
    return {
      rule: [...a.rule],
      text: ruleText(a.rule),
      hits: a.hits,
      pulls: a.pulls,
      precision: p,
      lower: klInverseLower(p, c),
      upper: klInverse(p, c),
      coverage: coverage(a.rule),
    }
  }

  const search = anchorsAlgorithm(forest.predict, x, train, {
    threshold,
    beamSize,
    bins,
    delta: ANCHOR_DELTA,
    epsilon: ANCHOR_EPSILON,
  })
  const steps: AnchorStep[] = []
  let best: { rule: number[]; hits: number; pulls: number } | undefined
  let samples = 0
  for (const { t, state } of iterate(search, { key: keyFromPath(seed, 2, at), maxSteps: d })) {
    if (t === 0) continue
    const beam = state.beam.map(describe)
    const found = state.best !== undefined && best === undefined
    if (state.best) best = { rule: [...state.best.rule], hits: state.best.hits, pulls: state.best.pulls }
    const key = best ? best.rule.join(',') : ''
    steps.push({
      length: state.length,
      beam,
      samples: state.samples,
      accepted: found ? beam.findIndex((b) => b.rule.join(',') === key) : -1,
    })
    samples = state.samples
  }

  const predicted = predictTest[at] ?? 0
  const chosen = best
  const covered = chosen ? test.flatMap((r, k) => (holds(r, chosen.rule) ? [k] : [])) : []
  const final = chosen ? describe(chosen) : null
  return {
    accuracy,
    majority,
    row: at,
    values: names.map((f, j) => `${NAMES[f]?.name ?? f}: ${valueText(f, x[j] ?? 0)}`),
    prediction: data.classes[predicted] ?? String(predicted),
    truth: data.classes[truthTest[at] ?? 0] ?? '',
    steps,
    anchor: final
      ? {
          text: final.text,
          predicates: final.rule.map((j) =>
            predicateText(names[j] ?? '', bounds[j]?.lower ?? 0, bounds[j]?.upper ?? 0),
          ),
          precision: final.precision,
          lower: final.lower,
          coverage: final.coverage,
        }
      : null,
    samples,
    testCovered: covered.length,
    testAgree: covered.filter((k) => predictTest[k] === predicted).length,
  }
}
