/**
 * Closed-form answers to three pretext tasks on a two-dimensional toy, for the pretext-task gallery of the
 * self-supervised-learning note. The data are a mixture of isotropic Gaussians (engine `mixture` of
 * `multivariateNormal` components): three blobs in a triangle, or eight blobs on a ring, which every rotation by a
 * multiple of 90 degrees maps onto itself. For each task the Bayes-optimal answer is exact:
 *
 * - masked prediction (hide x2, predict it from x1): the conditional density p(x2 | x1), a mixture of the components'
 *   x2 densities weighted by their posterior given x1;
 * - contrastive prediction (two views v = s + e of one source s, with e ~ N(0, sigma^2 I)): the pointwise mutual
 *   information log p(v2 | v1) - log p(v2) that the optimal InfoNCE critic learns, with p(v2 | v1) a Gaussian mixture;
 * - rotation prediction (the input is a point turned by 0, 90, 180 or 270 degrees, chosen uniformly): the posterior
 *   of each turn, proportional to the data density at the point turned back.
 */
import { multivariateNormal, normal } from 'omai-engine/dists'
import { mixture } from 'omai-engine/dists/compose'
import { keyFromPath } from 'omai-engine/random'
import { add, logsumexp, softmax, stack, sub, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'

export type ToyName = 'blobs' | 'ring'

/** A mixture of isotropic Gaussians: weights, means and one standard deviation per component. */
export interface Toy {
  readonly weights: readonly number[]
  readonly means: readonly (readonly [number, number])[]
  readonly sd: readonly number[]
}

const ring = Array.from({ length: 8 }, (_, k): [number, number] => [
  1.6 * Math.cos((k * Math.PI) / 4),
  1.6 * Math.sin((k * Math.PI) / 4),
])

export const TOYS: Record<ToyName, Toy> = {
  blobs: {
    weights: [1 / 3, 1 / 3, 1 / 3],
    means: [
      [-1.4, -0.8],
      [1.4, -0.8],
      [0, 1.4],
    ],
    sd: [0.45, 0.45, 0.45],
  },
  ring: { weights: ring.map(() => 1 / 8), means: ring, sd: ring.map(() => 0.35) },
}

/** The plotted square, [-LIMIT, LIMIT] on both axes. */
export const LIMIT = 3
const CELLS = 61
/** Grid coordinates shared by both axes. */
export const GRID = Array.from({ length: CELLS }, (_, i) => -LIMIT + (2 * LIMIT * i) / (CELLS - 1))
const ROWS = GRID.flatMap((y) => GRID.map((x) => [x, y]))

/** The toy as an engine mixture, with every component's spread widened by an extra variance. */
function density(toy: Toy, extraVariance = 0) {
  return mixture(
    { probs: [...toy.weights] },
    toy.means.map((m, k) => {
      const v = (toy.sd[k] ?? 1) ** 2 + extraVariance
      return multivariateNormal([...m], {
        covariance: [
          [v, 0],
          [0, v],
        ],
      })
    }),
  )
}

/** Reshape a flat field over ROWS into rows of the grid (row 0 at the bottom). */
const asGrid = (flat: readonly number[]): number[][] =>
  Array.from({ length: CELLS }, (_, r) => flat.slice(r * CELLS, (r + 1) * CELLS))

/** n points drawn from the toy, as rows. */
export function toySamples(toy: Toy, n: number, seed: number): number[][] {
  return toArray(density(toy).sample(keyFromPath(seed, 3), [n])) as number[][]
}

/** Posterior weights of the components given x1 alone, and the x2 mean and sd of each component. */
function componentsGivenX1(toy: Toy, x1: readonly number[]): Value {
  const logJoint = stack(
    toy.means.map((m, k) => add(normal(m[0], toy.sd[k] ?? 1).logProb(tensor([...x1])), Math.log(toy.weights[k] ?? 0))),
    -1,
  )
  return softmax(logJoint, -1)
}

/** Masked prediction: p(x2 | x1) on the grid (each column a density over x2), and the conditional mean and sd per column. */
export function maskedField(toy: Toy): { density: number[][]; mean: number[]; sd: number[] } {
  const post = toArray(componentsGivenX1(toy, GRID)) as number[][]
  const comps = toy.means.map((m, k) => normal(m[1], toy.sd[k] ?? 1))
  const each = comps.map((c) => toFlat(c.prob(tensor(GRID))))
  // density[r][c] = p(x2 = GRID[r] | x1 = GRID[c])
  const field = GRID.map((_, r) => GRID.map((_, c) => post[c].reduce((s, w, k) => s + w * (each[k]?.[r] ?? 0), 0)))
  const mean = GRID.map((_, c) => post[c].reduce((s, w, k) => s + w * (toy.means[k]?.[1] ?? 0), 0))
  const sd = GRID.map((_, c) => {
    const second = post[c].reduce((s, w, k) => s + w * ((toy.sd[k] ?? 0) ** 2 + (toy.means[k]?.[1] ?? 0) ** 2), 0)
    return Math.sqrt(Math.max(0, second - (mean[c] ?? 0) ** 2))
  })
  return { density: field, mean, sd }
}

/** The conditional mean and sd of x2 given one value of x1. */
export function maskedAt(toy: Toy, x1: number): { mean: number; sd: number } {
  const post = toFlat(componentsGivenX1(toy, [x1]))
  const mean = post.reduce((s, w, k) => s + w * (toy.means[k]?.[1] ?? 0), 0)
  const second = post.reduce((s, w, k) => s + w * ((toy.sd[k] ?? 0) ** 2 + (toy.means[k]?.[1] ?? 0) ** 2), 0)
  return { mean, sd: Math.sqrt(Math.max(0, second - mean * mean)) }
}

/**
 * Contrastive prediction: the pointwise mutual information log p(v2 | v1) - log p(v2), in nats, between the anchor
 * view v1 and every grid point v2, for views made by Gaussian jitter of standard deviation sigma.
 */
export function pmiField(toy: Toy, anchor: readonly [number, number], sigma: number): number[][] {
  const s2 = sigma * sigma
  const marginal = density(toy, s2)
  const logPost = toFlat(
    softmax(add(marginal.componentLogProbs(tensor([[...anchor]])), tensor([...toy.weights.map(Math.log)])), -1),
  )
  // Given component k and the first view, the second view is Gaussian around the shrunk first view.
  const conditional = mixture(
    { probs: logPost.map(Math.exp) },
    toy.means.map((m, k) => {
      const v = (toy.sd[k] ?? 1) ** 2
      const shrink = v / (v + s2)
      const c = (s2 * (2 * v + s2)) / (v + s2)
      return multivariateNormal([m[0] + shrink * (anchor[0] - m[0]), m[1] + shrink * (anchor[1] - m[1])], {
        covariance: [
          [c, 0],
          [0, c],
        ],
      })
    }),
  )
  const rows = tensor(ROWS)
  return asGrid(toFlat(sub(conditional.logProb(rows), marginal.logProb(rows))))
}

/** A point turned anticlockwise by k quarter turns. */
export const turn = (p: readonly number[], k: number): [number, number] => {
  const q = ((k % 4) + 4) % 4
  const [x, y] = [p[0] ?? 0, p[1] ?? 0]
  return q === 0 ? [x, y] : q === 1 ? [-y, x] : q === 2 ? [-x, -y] : [y, -x]
}

/** Rotation prediction: the posterior of each of the four turns, given a point that has been turned. */
export function rotationPosterior(toy: Toy, r: readonly [number, number]): number[] {
  const back = [0, 1, 2, 3].map((k) => turn(r, -k))
  return toFlat(softmax(density(toy).logProb(tensor(back)), -1))
}

/** Rotation prediction over the grid: the posterior that a point was not turned at all. */
export function uprightField(toy: Toy): number[][] {
  const d = density(toy)
  const logs = [0, 1, 2, 3].map((k) => d.logProb(tensor(ROWS.map((p) => turn(p, -k)))))
  const lse = logsumexp(stack(logs, -1), -1)
  return asGrid(toFlat(sub(logs[0] as Value, lse)).map(Math.exp))
}
