/** The data of both k-means figures: 300 points in three round Gaussian blobs, generated once on omai. */
import { makeBlobs } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'
import type { Vec2 as Point } from '../_shared/centres'

/** Blob centres on a circle of radius 3, 120° apart. */
const CENTRES = [0, 1, 2].map((j): Point => [3 * Math.cos((2 * Math.PI * j) / 3), 3 * Math.sin((2 * Math.PI * j) / 3)])

function generate() {
  // 100 points per blob with standard deviation 0.8, in a random order (makeBlobs shuffles the rows).
  const { data } = makeBlobs(keyFromPath(0, 'k-means/blobs'), { centers: CENTRES, counts: [100, 100, 100], sd: 0.8 })
  const points = (toArray(data.x) as number[][]).map((r): Point => [r[0], r[1]])
  return { points, x: points.map((p) => p[0]), y: points.map((p) => p[1]) }
}

let cached: ReturnType<typeof generate> | undefined

/** The points as rows, and their coordinates as columns for plotting. Generated on first use. */
export const blobData = () => (cached ??= generate())
