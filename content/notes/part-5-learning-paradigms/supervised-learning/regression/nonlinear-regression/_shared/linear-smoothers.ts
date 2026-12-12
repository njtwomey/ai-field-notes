/**
 * Helpers for the linear-smoother figures of this chapter (kernel regression, smoothing splines). A linear smoother's
 * estimate at a point x₀ is a weighted sum Σⱼ lⱼ(x₀) yⱼ of the responses, and the figures draw those weights (omai's
 * `smootherWeights` for the kernel smoothers; the smoothing-spline figure fits one spline per unit response).
 */

/** The unit response eⱼ of length n: 1 at index j, 0 elsewhere. */
export const unitResponse = (n: number, j: number): number[] => Array.from({ length: n }, (_, i) => (i === j ? 1 : 0))

/**
 * Silverman's equivalent kernel of the cubic smoothing spline, K(u) = ½ exp(−|u|/√2) sin(|u|/√2 + π/4). It
 * integrates to 1 and has negative side lobes beyond |u| = 3π/(2√2) ≈ 3.33.
 */
export const silvermanKernel = (u: number): number =>
  0.5 * Math.exp(-Math.abs(u) / Math.SQRT2) * Math.sin(Math.abs(u) / Math.SQRT2 + Math.PI / 4)

/**
 * The bandwidth of that kernel for the criterion Σᵢ (yᵢ − f(xᵢ))² + λ ∫ f''² with n points of design density
 * `density` at the target: h = (λ / (n · density))^{1/4} (Silverman 1984, whose criterion divides the sum by n).
 */
export const splineBandwidth = (lambda: number, n: number, density = 1): number => (lambda / (n * density)) ** 0.25

/** Draw weights as stems from zero: one NaN-broken polyline, for a `lines` layer. */
export function stems(x: number[], w: number[]): { x: number[]; y: number[] } {
  return { x: x.flatMap((xi) => [xi, xi, NaN]), y: w.flatMap((wi) => [0, wi, NaN]) }
}
