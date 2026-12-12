/**
 * Fisher's projection view of LDA for its figure: two Gaussian classes in the plane (the worked example of the LDA
 * note: means (0, 0) and (2, 1), shared covariance with unit variances and correlation 0.5), omai's linear
 * discriminant for Fisher's direction and the pooled covariance, and the projections of the sample onto any unit
 * direction with Fisher's criterion along it.
 */
import { gaussianClasses } from 'omai-engine/datasets'
import { linearDiscriminant } from 'omai-engine/learn'
import { keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'

export type P2 = [number, number]

export interface FisherSample {
  readonly x: P2[]
  readonly y: number[]
  /** Sample class means. */
  readonly means: [P2, P2]
  /** Overall mean, where the projection line is drawn through. */
  readonly centre: P2
  /** Pooled within-class covariance [s11, s12, s22] (maximum likelihood). */
  readonly pooled: [number, number, number]
  /** Fisher's direction (unit length), from the fitted linear discriminant. */
  readonly fisher: P2
}

/** n points per class from sample `seed`, with LDA fitted to them. */
export function fisherSample(n: number, seed: number): FisherSample {
  const g = gaussianClasses(keyFromPath(41, seed), {
    means: [
      [0, 0],
      [2, 1],
    ],
    covariances: [
      [1, 0.5],
      [0.5, 1],
    ],
    n: [n, n],
  })
  const x = (toArray(g.data.x) as number[][]).map((r): P2 => [r[0], r[1]])
  const y = Array.from(toFlat(g.data.y))
  const fit = linearDiscriminant().fit({ x, y })
  const { means, covariance, scalings } = fit.params
  const w: P2 = [scalings[0][0], scalings[1][0]]
  const len = Math.hypot(w[0], w[1])
  return {
    x,
    y,
    means: [
      [means[0][0], means[0][1]],
      [means[1][0], means[1][1]],
    ],
    centre: [(means[0][0] + means[1][0]) / 2, (means[0][1] + means[1][1]) / 2],
    pooled: [covariance[0][0], covariance[0][1], covariance[1][1]],
    fisher: [w[0] / len, w[1] / len],
  }
}

/**
 * Along the unit direction w: the projections z = w·(x − centre) of each class, and the separation of the projected
 * class means in pooled standard deviations, |w·(m₁ − m₀)| / √(wᵀΣw), whose square is Fisher's criterion up to a
 * constant. Its largest value over all w is the sample Mahalanobis distance between the means, reached at Fisher's
 * direction.
 */
export function projectOnto(sample: FisherSample, w: P2) {
  const z = sample.x.map((p) => w[0] * (p[0] - sample.centre[0]) + w[1] * (p[1] - sample.centre[1]))
  const [m0, m1] = sample.means
  const gap = w[0] * (m1[0] - m0[0]) + w[1] * (m1[1] - m0[1])
  const [a, b, c] = sample.pooled
  const spread = Math.sqrt(a * w[0] * w[0] + 2 * b * w[0] * w[1] + c * w[1] * w[1])
  // Training error of the threshold at the midpoint of the projected means (z = 0), class 1 on the side of its mean.
  const sign = gap >= 0 ? 1 : -1
  const wrong = z.filter((v, i) => (sign * v > 0 ? 1 : 0) !== sample.y[i]).length
  return {
    z0: z.filter((_, i) => sample.y[i] === 0),
    z1: z.filter((_, i) => sample.y[i] === 1),
    separation: Math.abs(gap) / spread,
    error: wrong / z.length,
  }
}
