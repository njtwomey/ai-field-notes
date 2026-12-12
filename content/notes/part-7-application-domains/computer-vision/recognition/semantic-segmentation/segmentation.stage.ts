/**
 * The semantic-segmentation figure's training run, in the site's stage worker: `trainSegmentation` from the
 * sub-chapter's `_shared/pixel-segmentation.ts` (the engine's `shapes`, layers, `fit` and metrics) with progress.
 */
import { type SegRun, type SegSetup, trainSegmentation } from '../_shared/pixel-segmentation.ts'

/** Train the setup's network, reporting the share of steps done every ten steps. */
export function train(setup: SegSetup, progress: (fraction: number) => void): SegRun {
  return trainSegmentation(setup, (step) => {
    if (step % 10 === 0) progress(step / setup.steps)
  })
}
