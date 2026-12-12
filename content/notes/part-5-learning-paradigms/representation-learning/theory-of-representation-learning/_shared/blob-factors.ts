/**
 * A two-factor image world for the disentanglement figures: a 16 by 16 image of a round Gaussian blob whose
 * horizontal position and width are the two generative factors. Each factor is a fixed affine function of one
 * coordinate of a standard Gaussian latent z, so the axes of z are the disentangled directions and a rotation of z
 * (which leaves its distribution unchanged) gives an entangled code that generates the same images.
 */

/** The image side in pixels. */
export const SIDE = 16

/** The blob's horizontal centre in pixels for latent z1 (clamped to the image). */
export function positionOf(z1: number): number {
  return Math.min(SIDE - 2, Math.max(1, 7.5 + 2.2 * z1))
}

/** The blob's width (standard deviation) in pixels for latent z2 (clamped). */
export function widthOf(z2: number): number {
  return Math.min(3.5, Math.max(0.6, 1.6 + 0.5 * z2))
}

/** The image for latent (z1, z2), rows top to bottom, values in [0, 1]. */
export function render(z1: number, z2: number): number[][] {
  const p = positionOf(z1)
  const w = widthOf(z2)
  const centre = (SIDE - 1) / 2
  return Array.from({ length: SIDE }, (_, r) =>
    Array.from({ length: SIDE }, (_, c) => Math.exp(-((c - p) ** 2 + (r - centre) ** 2) / (2 * w * w))),
  )
}

/** The latent z = c1 u1 + c2 u2 decoded from a code rotated by theta, with u1 = (cos, sin) and u2 = (-sin, cos). */
export function fromCode(c1: number, c2: number, theta: number): [number, number] {
  const c = Math.cos(theta)
  const s = Math.sin(theta)
  return [c * c1 - s * c2, s * c1 + c * c2]
}

/**
 * A strip of images that traverses one code coordinate over `values` with the other held at 0, side by side with one
 * blank (NaN) column between images, rows top to bottom.
 */
export function traversal(which: 0 | 1, values: readonly number[], theta: number): number[][] {
  const images = values.map((v) => {
    const [z1, z2] = which === 0 ? fromCode(v, 0, theta) : fromCode(0, v, theta)
    return render(z1, z2)
  })
  return Array.from({ length: SIDE }, (_, r) =>
    images.flatMap((img, k) => (k === 0 ? img[r] : [Number.NaN, ...img[r]])),
  )
}
