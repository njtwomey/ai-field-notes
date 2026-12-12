/**
 * The 2-d point clouds of the autoencoder figures, from omai-engine's dataset generators: two moons and a pinwheel
 * (arms labelled by class), drawn from a key path so that a figure and its worker stage make the same points.
 */
import { generate } from 'omai-engine/data'
import { moons, pinwheel } from 'omai-engine/datasets'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'

/** A point cloud: rows and their integer labels. */
export interface PointCloud {
  readonly x: number[][]
  readonly y: number[]
}

/**
 * The fixed 2-d points of the residual-quantisation figures: a pinwheel, two moons or a standard normal, from a key path.
 *
 * @param kind - Which cloud.
 * @param n - How many points.
 * @param path - The key path.
 * @returns The rows.
 */
export function namedCloud(kind: 'pinwheel' | 'moons' | 'gaussian', n: number, path: string): number[][] {
  if (kind === 'gaussian') return toArray(new Generator(keyFromPath(0, path)).normal([n, 2])) as number[][]
  return pointCloud(
    kind === 'moons' ? { kind, n, noise: 0.08, path } : { kind: 'pinwheel', n, arms: 4, noise: 0.05, path },
  ).x
}

/** A point cloud's recipe, plain data so that it can cross to a worker. */
export type CloudSpec =
  | { readonly kind: 'moons'; readonly n: number; readonly noise: number; readonly path: string }
  | {
      readonly kind: 'pinwheel'
      readonly n: number
      readonly arms: number
      readonly noise: number
      readonly path: string
    }

/**
 * Make a point cloud.
 *
 * @param spec - Which data, how many points, the noise (and the arms of a pinwheel) and the key path.
 * @returns Rows and labels.
 */
export function pointCloud(spec: CloudSpec): PointCloud {
  const key = keyFromPath(0, spec.path)
  const made =
    spec.kind === 'moons'
      ? generate(moons, { knobs: { n: spec.n, noise: spec.noise }, key })
      : generate(pinwheel, { knobs: { n: spec.n, arms: spec.arms, noise: spec.noise }, key })
  return { x: toArray(made.data.x) as number[][], y: Array.from(toFlat(made.data.y), Number) }
}
