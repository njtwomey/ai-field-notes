/**
 * The neural-program-synthesis figure's study, in the stage worker: train the attribute predictor on random list
 * programs and count the programs each search order checks on the test tasks (`guidedSearch` in the sub-chapter's
 * `_shared/list-programs`).
 */
import { type GuidedSearchInput, type GuidedSearchResult, guidedSearch } from '../_shared/list-programs'

/** Run the study for one setting of the figure's fields. */
export function runGuidedSearch(input: GuidedSearchInput, progress: (fraction: number) => void): GuidedSearchResult {
  return guidedSearch(input, progress)
}
