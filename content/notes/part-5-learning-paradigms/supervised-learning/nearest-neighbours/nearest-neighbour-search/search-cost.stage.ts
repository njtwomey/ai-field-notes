import { searchCost, type SearchCostInput, type SearchCostResult } from '../_shared/neighbours'

/** Distance evaluations of exact k-d and ball tree queries against the dimension, in the stage worker. */
export function cost(input: SearchCostInput, progress: (fraction: number) => void): SearchCostResult {
  return searchCost(input, progress)
}
