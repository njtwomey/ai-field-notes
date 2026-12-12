/** The masked-word fill-in in the site's stage worker (see `word-fill.ts`). */
import { type WordFillInput, type WordFillResult, wordFill } from './word-fill'

/** Runs {@link wordFill} for the figure. */
export function fill(input: WordFillInput, progress: (fraction: number) => void): WordFillResult {
  return wordFill(input, progress)
}
