/**
 * The hyphenation showcase's data and fixed settings: the held-out split of omai-engine's Moby sample (shared with the
 * CRF page, ./crf-run), the margins, Liang's published en-US patterns with their matches, and the taggers' worker.
 */
import { hyphenationPatternsEnUs } from 'omai-engine/datasets'
import { hyphenate, type HyphenationPatterns, type PatternMatch } from 'omai-engine/text'
import { hyphenationSplit, hyphensOf } from './crf-run'

export type { TaggerSettings } from './tagger'

/** Margins: every dictionary point counts (Moby splits off single letters, as in "a-bout"). */
export const MARGINS = { leftMin: 1, rightMin: 1 } as const

/** The split with the held-out words and tags, and every listed word's dictionary hyphens. */
export function hyphenationData() {
  const split = hyphenationSplit()
  const word = (i: number) => split.words[i] ?? ''
  const tags = (i: number) => split.tags[i] ?? []
  const truth = new Map(split.words.map((w, i) => [w, hyphensOf(tags(i))] as const))
  return {
    split,
    trainWords: split.train.map(word),
    testWords: split.test.map(word),
    testTags: split.test.map(tags),
    testSet: new Set(split.test.map(word)),
    truth,
  }
}
export type HyphenationData = ReturnType<typeof hyphenationData>

/** Liang's patterns as TeX publishes them for US English (hyph-en-us, with its exceptions). */
export const liangPatterns = (): HyphenationPatterns => hyphenationPatternsEnUs()

/** Liang's hyphens of a word (the letters a hyphen follows) with every pattern that matched ".word.". */
export function liangHyphens(
  patterns: HyphenationPatterns,
  word: string,
): { hyphens: number[]; matches: PatternMatch[] } {
  const r = hyphenate(word, patterns, MARGINS)
  return { hyphens: r.points.map((p) => p - 1), matches: r.matches }
}

export const createTaggerWorker = () => new Worker(new URL('./tagger.worker.ts', import.meta.url), { type: 'module' })
