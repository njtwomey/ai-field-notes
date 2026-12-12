/**
 * The density that mean shift climbs, on a grid: a kernel density estimate with one isotropic bandwidth h, for the
 * Gaussian kernel or, for flat-kernel mean shift, its shadow, the Epanechnikov profile (1 - r²/h²)₊ (Cheng 1995).
 * omai's `gaussianKde` scales its kernel by the data covariance and has no flat-kernel shadow, so this stands in for
 * an isotropic estimate (sketched in OMAI_ENGINE_GAPS.md under clustering-5); the distances come from omai.
 */
import { squaredDistancesToCentres } from 'omai-engine/cluster'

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
  const d2 = squaredDistancesToCentres(cells, data)
  const n = data.length
  const profile =
    kernel === 'gaussian' ? (r2: number) => Math.exp(-r2 / (2 * h * h)) : (r2: number) => Math.max(0, 1 - r2 / (h * h))
  const flat = cells.map((_, c) => {
    let s = 0
    for (let i = 0; i < n; i++) s += profile(d2[c * n + i])
    return s
  })
  const top = Math.max(...flat) || 1
  return ys.map((_, r) => xs.map((_, c) => flat[r * xs.length + c] / top))
}
