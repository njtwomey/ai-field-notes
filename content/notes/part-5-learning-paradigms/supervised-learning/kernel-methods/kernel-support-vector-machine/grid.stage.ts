/**
 * The held-out study behind `KernelSvmGrid`, run in the site's stage worker: an RBF SVM trained at every (C, γ) of a
 * logarithmic grid and scored on fresh data.
 */
import { type GridSetting, heldOutGrid } from '../_shared/kernelSvm'

/**
 * Held-out accuracy over the (C, γ) grid.
 *
 * @param input - The data set, training size, noise and seed.
 * @param progress - Called with the share of the grid done.
 * @returns Accuracy rows over γ (bottom-up) and columns over C.
 */
export function svmGrid(input: GridSetting, progress: (fraction: number) => void): number[][] {
  return heldOutGrid(input, progress)
}
