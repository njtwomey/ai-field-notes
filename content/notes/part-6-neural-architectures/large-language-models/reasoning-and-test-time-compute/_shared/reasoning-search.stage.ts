/**
 * The search study of the search-over-reasoning-steps figure in the site's stage worker: beam search under a process
 * reward against best-of-N and the vote, averaged over toy problems. Plain objects in and out.
 */
import { type SearchOptions, type SearchResult, searchStudy } from './reasoning-search.ts'

/** Runs {@link searchStudy} for the figure. */
export function search(input: SearchOptions, progress: (fraction: number) => void): SearchResult {
  return searchStudy(input, progress)
}
