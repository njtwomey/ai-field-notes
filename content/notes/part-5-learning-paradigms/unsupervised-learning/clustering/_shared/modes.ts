/**
 * The density that mean shift climbs, on a grid: a kernel density estimate with one isotropic bandwidth h (engine
 * `kde`), for the Gaussian kernel or, for flat-kernel mean shift, its shadow, the Epanechnikov kernel on the ball of
 * radius h (Cheng 1995).
 */
import { kde } from 'omai-engine/stats'
import { toFlat } from 'omai-engine/tensor'

export type MeanShiftKernel = 'gaussian' | 'flat'

/**
 * Density on the grid xs × ys, rows along y with row 0 at the bottom (omai-render's heatmap order), normalised to a
 * maximum of 1 (only its shape matters for the climb).
 */
export function kdeGrid(
  data: readonly (readonly number[])[],
  xs: readonly number[],
  ys: readonly number[],
  h: number,
  kernel: MeanShiftKernel,
): number[][] {
  const cells = ys.flatMap((y) => xs.map((x) => [x, y]))
  const fit = kde(
    data.map((r) => [...r]),
    { bandwidth: h, kernel: kernel === 'gaussian' ? 'gaussian' : 'epanechnikov' },
  )
  const flat = Array.from(toFlat(fit.evaluate(cells)))
  const top = Math.max(...flat) || 1
  return ys.map((_, r) => xs.map((_, c) => flat[r * xs.length + c] / top))
}
