/**
 * Worker stage of the variational and domain-decomposition figure: the four networks of `variational.ts` trained on the
 * same interface problem from the same weights. Inputs and results are plain data.
 */
import { trainVariational, variationalMethods, type VariationalOptions, type VariationalRun } from './variational.ts'

/** The strong, energy, weak and decomposed networks in that order, reporting the share of methods done as progress. */
export function variationalRuns(input: VariationalOptions, progress: (fraction: number) => void): VariationalRun[] {
  return variationalMethods.map((method, i) => {
    const run = trainVariational(method, input)
    progress((i + 1) / variationalMethods.length)
    return run
  })
}
