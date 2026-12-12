import {
  cqrStudy,
  type CqrInput,
  type CqrResult,
  type FanInput,
  type FanResult,
  quantileFan,
  treeQuantiles,
  type TreeInput,
  type TreeResult,
} from './quantile-studies'

/** The fan of linear quantile regressions, in the stage worker. */
export function fan(input: FanInput, progress: (fraction: number) => void): FanResult {
  return quantileFan(input, progress)
}

/** The coverage study of conformalised quantile regression, in the stage worker. */
export function cqr(input: CqrInput, progress: (fraction: number) => void): CqrResult {
  return cqrStudy(input, progress)
}

/** Quantile bands from a quantile regression forest and quantile boosting, in the stage worker. */
export function trees(input: TreeInput, progress: (fraction: number) => void): TreeResult {
  return treeQuantiles(input, progress)
}
