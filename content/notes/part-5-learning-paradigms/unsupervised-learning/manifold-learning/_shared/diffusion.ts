/**
 * Diffusion-map studies for the diffusion-maps figure: a circle sampled unevenly, and the engine's diffusion map split
 * into its eigenvalues and unscaled eigenvectors so that any diffusion time can be shown without refitting.
 */
import { diffusionMap } from 'omai-engine/manifold'
import { keyFromPath, normal, uniform } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

/**
 * n points on the unit circle at angles theta = 2 pi u - 0.7 sin(2 pi u), u uniform on [0, 1), plus Gaussian noise of
 * standard deviation 0.02: the density of angles is about 5.7 times higher at theta = 0 than at theta = pi.
 */
export function unevenCircle(n: number, seed: number): { x: number[][]; theta: number[] } {
  const u = toFlat(uniform(keyFromPath(0, seed, 0), [n]))
  const e = toFlat(normal(keyFromPath(0, seed, 1), [n, 2]))
  const theta = u.map((v) => 2 * Math.PI * v - 0.7 * Math.sin(2 * Math.PI * v))
  const x = theta.map((a, i) => [Math.cos(a) + 0.02 * e[2 * i], Math.sin(a) + 0.02 * e[2 * i + 1]])
  return { x, theta: theta.map((a) => (a < 0 ? a + 2 * Math.PI : a)) }
}

/**
 * The leading m non-trivial eigenpairs of a diffusion map: the right eigenvectors psi_l of P (scaled so that
 * sum_z pi(z) psi_l(z)^2 = 1 up to the engine's normalisation) and their eigenvalues lambda_l. The engine's
 * `diffusionMap` returns only lambda^t psi; fitting at t = 1 and t = 2 gives lambda as the ratio of the two. Stands
 * in for eigenvalues in the engine's fitted parameters.
 *
 * @param x - The rows.
 * @param alpha - The density normalisation in [0, 1].
 * @param bandwidth - The kernel width epsilon as a multiple of the median squared distance.
 * @param m - How many eigenpairs.
 * @returns psi [n, m] and lambda [m]; the diffusion coordinates at time t are lambda_l^t psi_l.
 */
export function diffusionSpectrum(
  x: readonly (readonly number[])[],
  alpha: number,
  bandwidth: number,
  m: number,
): { psi: number[][]; lambda: number[] } {
  const rows = x.map((r) => [...r])
  const one = diffusionMap({ nComponents: m, alpha, bandwidth, time: 1 }).fit({ x: rows }).params.embedding
  const two = diffusionMap({ nComponents: m, alpha, bandwidth, time: 2 }).fit({ x: rows }).params.embedding
  const lambda = Array.from({ length: m }, (_, c) => {
    let num = 0
    let den = 0
    one.forEach((r, i) => {
      num += two[i][c] * r[c]
      den += r[c] * r[c]
    })
    return den > 0 ? num / den : 0
  })
  return { psi: one.map((r) => r.map((v, c) => (lambda[c] !== 0 ? v / lambda[c] : 0))), lambda }
}
