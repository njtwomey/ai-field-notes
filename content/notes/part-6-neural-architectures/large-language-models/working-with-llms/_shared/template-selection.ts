/**
 * Choosing a prompt template by its score on a development set, for the note on prompting. Each of K templates has a
 * true accuracy, spread evenly over a band around a base accuracy. Scoring a template on n development examples gives
 * a binomial count of correct answers; the template with the best development score is chosen, and its development
 * score overstates its true accuracy because the maximum of noisy scores is biased upwards. Repeated draws give the
 * expected overstatement. All draws come from omai-engine's binomial sampler with seeded keys.
 */
import { binomial, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

/** A template study: the true accuracies, one draw of development scores and the averages over many draws. */
export interface TemplateStudy {
  /** True accuracy of each template. */
  readonly truth: readonly number[]
  /** Development accuracy of each template in the shown draw. */
  readonly dev: readonly number[]
  /** The template chosen in the shown draw. */
  readonly chosen: number
  /** Mean over repeats of the chosen template's development accuracy. */
  readonly meanChosenDev: number
  /** Mean over repeats of the chosen template's true accuracy. */
  readonly meanChosenTrue: number
  /** Share of repeats that chose the truly best template. */
  readonly pickedBest: number
}

/**
 * Run the study.
 *
 * @param templates - The number of templates K (at least 1).
 * @param examples - Development examples n (at least 1).
 * @param base - The mean true accuracy (0 to 1).
 * @param spread - The width of the band of true accuracies (the best minus the worst).
 * @param seed - Integer seed.
 * @param repeats - Repeated draws for the averages.
 * @returns The study.
 */
export function templateStudy(
  templates: number,
  examples: number,
  base: number,
  spread: number,
  seed: number,
  repeats = 400,
): TemplateStudy {
  const k = Math.max(1, Math.round(templates))
  const n = Math.max(1, Math.round(examples))
  const clamp = (p: number): number => Math.min(1, Math.max(0, p))
  const truth = Array.from({ length: k }, (_, i) => clamp(base + spread * (k === 1 ? 0 : i / (k - 1) - 0.5)))
  // One binomial call per template: column r is draw r (draw 0 is the one shown).
  const counts = truth.map((p, i) => toFlat(binomial(keyFromPath(seed, i), n, p, [repeats + 1])))
  const draw = (r: number): number[] => counts.map((c) => (c[r] ?? 0) / n)
  const argmax = (xs: readonly number[]): number => xs.reduce((b, v, i) => (v > (xs[b] ?? -1) ? i : b), 0)
  const dev = draw(0)
  const chosen = argmax(dev)
  let devSum = 0
  let trueSum = 0
  let best = 0
  for (let r = 1; r <= repeats; r++) {
    const d = draw(r)
    const c = argmax(d)
    devSum += d[c] ?? 0
    trueSum += truth[c] ?? 0
    if (c === k - 1) best += 1
  }
  return {
    truth,
    dev,
    chosen,
    meanChosenDev: devSum / repeats,
    meanChosenTrue: trueSum / repeats,
    pickedBest: best / repeats,
  }
}

/** The expected development and true accuracy of the chosen template for each number of templates. */
export function optimismCurve(
  counts: readonly number[],
  examples: number,
  base: number,
  spread: number,
  seed: number,
  repeats = 400,
): { readonly dev: number[]; readonly truth: number[]; readonly best: number[] } {
  const studies = counts.map((k) => templateStudy(k, examples, base, spread, seed, repeats))
  return {
    dev: studies.map((s) => s.meanChosenDev),
    truth: studies.map((s) => s.meanChosenTrue),
    best: studies.map((s) => Math.max(...s.truth)),
  }
}
