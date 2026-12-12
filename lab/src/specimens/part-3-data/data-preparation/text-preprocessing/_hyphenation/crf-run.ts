/**
 * The hyphenation CRF's run, shared by the page and its worker: the settings, the held-out split of omai-engine's
 * Moby sample (hyphenationWords), the CRF++ template presets and the gap scores (precision, recall and F₀.₅ of the
 * hyphens over every gap between two letters of the held-out words).
 */
import { hyphenationWords } from 'omai-engine/datasets'
import { fbetaScore, precisionScore, recallScore } from 'omai-engine/metrics'
import type { CrfParams } from 'omai-engine/pgm'
import { keyFromPath, permutation } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

/** What one training run is given (cloneable, posted to the worker). */
export interface CrfRunInput {
  readonly templates: string
  /** Training words (0: all of the training split). */
  readonly trainWords: number
  /** CRF++'s -f: attributes seen fewer times are dropped. */
  readonly minFrequency: number
  readonly maxIterations: number
  /** L1 and L2 coefficients (c1 > 0 trains by OWL-QN). */
  readonly c1: number
  readonly c2: number
}

export interface GapScores {
  readonly precision: number
  readonly recall: number
  readonly fHalf: number
}

/** What the worker returns: the fitted parameters, the curves of the run and the held-out scores. */
export interface CrfRunResult {
  readonly params: CrfParams
  readonly history: {
    readonly iteration: number[]
    readonly objective: number[]
    readonly nonzeros: number[]
    readonly scoredAt: number[]
    readonly precision: number[]
    readonly recall: number[]
    readonly fHalf: number[]
  }
  readonly viterbi: GapScores
  readonly posterior: GapScores
  readonly iterations: number
  readonly converged: boolean
  readonly trainWords: number
  readonly ms: number
}

/** The words and their tags (1: a hyphen follows the letter), shuffled once by a fixed key; one in five held out. */
export function hyphenationSplit() {
  const d = hyphenationWords()
  const words = d.tokens.map((t) => t.join(''))
  const order = Array.from(toFlat(permutation(keyFromPath(0, 'lab/hyphenation/split'), words.length)))
  const cut = Math.round(0.2 * words.length)
  return { words, tags: d.tags.map((t) => [...t]), test: order.slice(0, cut), train: order.slice(cut) }
}

/** Hyphen positions of a tag sequence: the letters a hyphen follows. */
export const hyphensOf = (tags: readonly number[]) =>
  tags.flatMap((t, i) => (t === 1 && i < tags.length - 1 ? [i] : []))

/** Precision, recall and F₀.₅ of predicted hyphens over every gap of the words (the last letter has none). */
export function gapScores(truth: readonly (readonly number[])[], predicted: readonly (readonly number[])[]): GapScores {
  const yt: number[] = []
  const yp: number[] = []
  truth.forEach((t, w) => {
    for (let i = 0; i < t.length - 1; i++) {
      yt.push(t[i])
      yp.push(predicted[w]?.[i] ?? 0)
    }
  })
  return {
    precision: precisionScore(yt, yp, { zeroDivision: 0 }).estimate.value,
    recall: recallScore(yt, yp, { zeroDivision: 0 }).estimate.value,
    fHalf: fbetaScore(yt, yp, { beta: 0.5, zeroDivision: 0 }).estimate.value,
  }
}

/**
 * CRF++ templates over the token tables of hyphenationTables (column 0 the letter, column 1 its class V or C). The
 * label of letter 0 says whether a hyphen falls in the gap after it, between offsets 0 and +1.
 */
export const HYPHENATION_TEMPLATES: Record<string, string> = {
  classic: [
    '# letters -2 ... +3 around the gap after the current letter',
    'U00:%x[-2,0]',
    'U01:%x[-1,0]',
    'U02:%x[0,0]',
    'U03:%x[1,0]',
    'U04:%x[2,0]',
    'U05:%x[3,0]',
    '# bigrams, trigrams and a 4-gram across the gap',
    'U10:%x[-1,0]/%x[0,0]',
    'U11:%x[0,0]/%x[1,0]',
    'U12:%x[1,0]/%x[2,0]',
    'U20:%x[-1,0]/%x[0,0]/%x[1,0]',
    'U21:%x[0,0]/%x[1,0]/%x[2,0]',
    'U30:%x[-1,0]/%x[0,0]/%x[1,0]/%x[2,0]',
    '# the vowel/consonant pattern',
    'U40:%x[-1,1]/%x[0,1]/%x[1,1]/%x[2,1]',
    'B',
  ].join('\n'),
  minimal: ['U00:%x[0,0]', 'U01:%x[1,0]', 'U10:%x[0,0]/%x[1,0]', 'B'].join('\n'),
  classes: ['U00:%x[0,1]', 'U01:%x[1,1]', 'U10:%x[-1,1]/%x[0,1]/%x[1,1]/%x[2,1]', 'B'].join('\n'),
}
