import { type ImportanceInput, type ImportanceResult, importanceStudy } from './importance'

/** Out-of-bag error, test error and importances of a regression forest, in the stage worker. */
export function study(input: ImportanceInput, progress: (fraction: number) => void): ImportanceResult {
  return importanceStudy(input, progress)
}
