/**
 * The data of the model-selection figure, generated once on omai: 400 points from three axis-aligned Gaussians. Two
 * are long and thin, parallel and close together; the third is small and round.
 */
import { Generator, keyFromPath, permutation } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import type { Vec2 as Point } from '../_shared/centres'

/** Points per component (weights 0.4, 0.4 and 0.2 of 400), means and standard deviations along each axis. */
const COMPONENTS: { n: number; mean: Point; sd: Point }[] = [
  { n: 160, mean: [0, 1.2], sd: [2.2, 0.35] },
  { n: 160, mean: [0, -1.2], sd: [2.2, 0.35] },
  { n: 80, mean: [4, 3.5], sd: [0.4, 0.4] },
]

function generate() {
  const total = COMPONENTS.reduce((a, c) => a + c.n, 0)
  const z = toArray(new Generator(keyFromPath(0, 'gaussian-mixture-model/blobs')).normal([total, 2])) as number[][]
  const rows: Point[] = []
  for (const c of COMPONENTS)
    for (let i = 0; i < c.n; i++) {
      const [u, v] = z[rows.length]
      rows.push([c.mean[0] + c.sd[0] * u, c.mean[1] + c.sd[1] * v])
    }
  // A random order, so that the first n points are a random subsample of all 400.
  const order = toFlat(permutation(keyFromPath(0, 'gaussian-mixture-model/order'), total))
  const points = order.map((i) => rows[i])
  return { points, x: points.map((p) => p[0]), y: points.map((p) => p[1]) }
}

let cached: ReturnType<typeof generate> | undefined

/** The points as rows, and their coordinates as columns for plotting. Generated on first use. */
export const blobData = () => (cached ??= generate())
