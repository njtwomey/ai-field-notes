/**
 * PCA frames of planar point clouds and canonical poses for the canonicalisation-and-frame-averaging figure, as plane
 * frames (an origin and a first axis) the figure can draw. The frames come from omai-engine (`pcaFrames` and
 * `canonicalPose` for SO(2), batched over clouds, and `toFrame`); the 'solver' rule, which keeps the eigen-solver's
 * sign convention and so is not equivariant, is the figure's counter-example and is read off the first PCA frame.
 */
import { canonicalPose, pcaFrames, toFrame } from 'omai-engine/nn'
import { fromStorage, toFlat } from 'omai-engine/tensor'

/** A point or vector of the plane. */
export type Vec2 = [number, number]

/**
 * A frame of the plane: an origin and a rotation whose first column is `axis` and whose second column is `axis`
 * turned a quarter turn anticlockwise, so the rotation has determinant +1.
 */
export interface Frame {
  readonly origin: Vec2
  readonly axis: Vec2
}

/** How the canonical frame picks the sign of its axes. */
export type SignRule = 'moment' | 'solver'

/** The frames of one cloud, with its covariance eigenvalues. */
export interface CloudFrames {
  /** The two SO(2) PCA frames: the principal axis with the solver's sign first, then its negative. */
  readonly frames: [Frame, Frame]
  /** The canonical pose: axes signed by positive third moments (engine `canonicalPose`, group SO). */
  readonly canonical: Frame
  /** The eigenvalues of the covariance (1/n) sum (x_i - c)(x_i - c)^T, largest first. */
  readonly spread: Vec2
}

/** Clouds of equal size as one tensor [B, n, 2]. */
function stack(clouds: readonly (readonly Vec2[])[]) {
  const n = clouds[0].length
  const x = new Float64Array(clouds.length * n * 2)
  clouds.forEach((c, b) => c.forEach(([px, py], k) => x.set([px, py], (b * n + k) * 2)))
  return fromStorage(x, [clouds.length, n, 2], 'float64')
}

/** The PCA frames and canonical pose of every cloud (all the same size), from two batched engine calls. */
export function framesOf(clouds: readonly (readonly Vec2[])[]): CloudFrames[] {
  if (clouds.length === 0) return []
  const x = stack(clouds)
  const pf = pcaFrames(x, { group: 'SO' })
  const pose = canonicalPose(x, { group: 'SO' })
  const [rotations, origins, values, canonical] = [pf.rotations, pf.origins, pf.eigenvalues, pose.rotation].map(toFlat)
  return clouds.map((_, b) => {
    const origin: Vec2 = [origins[2 * b], origins[2 * b + 1]]
    // Rotations [B, 2, 2, 2] (frame, row, column): the first column of each is the frame's first axis.
    const frame = (j: number): Frame => ({ origin, axis: [rotations[b * 8 + j * 4], rotations[b * 8 + j * 4 + 2]] })
    return {
      frames: [frame(0), frame(1)],
      canonical: { origin, axis: [canonical[b * 4], canonical[b * 4 + 2]] },
      spread: [values[2 * b], values[2 * b + 1]],
    }
  })
}

/** The canonical frame under a sign rule: third moments ('moment', equivariant) or the solver's sign ('solver'). */
export function canonicalFrame(f: CloudFrames, rule: SignRule): Frame {
  return rule === 'moment' ? f.canonical : f.frames[0]
}

/** The coordinates of the points in a frame, R^T (x - origin), by the engine's `toFrame`. */
export function inFrame(cloud: readonly Vec2[], frame: Frame): Vec2[] {
  const [a, b] = frame.axis
  const flat = toFlat(
    toFrame(
      [...cloud],
      [
        [a, -b],
        [b, a],
      ],
      [...frame.origin],
    ),
  )
  return cloud.map((_, i) => [flat[2 * i], flat[2 * i + 1]])
}

/** The cloud turned anticlockwise by `angle` radians about the origin. */
export function rotateCloud(cloud: readonly Vec2[], angle: number): Vec2[] {
  const [c, s] = [Math.cos(angle), Math.sin(angle)]
  return cloud.map(([x, y]) => [c * x - s * y, s * x + c * y])
}
