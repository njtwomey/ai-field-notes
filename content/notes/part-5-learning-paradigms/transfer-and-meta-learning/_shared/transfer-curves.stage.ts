/**
 * The stage-worker entry of the transfer-learning overview figure: learning curves of target-only, source-only, pooled
 * and source-centred logistic regressions (`transfer-curves.ts`), returning plain arrays.
 */
import { type TransferInput, type TransferStudy, transferStudy } from './transfer-curves'

/** The four learning curves and the samples for the scatter. */
export function transferCurves(input: TransferInput, progress: (fraction: number) => void): TransferStudy {
  return transferStudy(input, progress)
}
