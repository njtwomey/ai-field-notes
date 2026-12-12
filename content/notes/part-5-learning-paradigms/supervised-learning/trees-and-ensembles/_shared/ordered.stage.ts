import { type OrderedInput, type OrderedResult, orderedStudy } from './ordered'

/** Greedy, out-of-fold and ordered target statistics against the cardinality of a noise feature, in the stage worker. */
export function study(input: OrderedInput, progress: (fraction: number) => void): OrderedResult {
  return orderedStudy(input, progress)
}
