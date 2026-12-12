/**
 * A coordinate network for a ray-cast world: an MLP from a camera pose (x, y, θ) to the distances of R rays across the
 * field of view. The training set is the ray caster itself, run at poses drawn uniformly over the free floor and
 * headings. Inputs pass through a fixed positional encoding first (sines and cosines at octave frequencies, as in
 * NeRF), because a plain MLP fits the low frequencies of a function first and the walls' edges are high frequencies.
 */

import { xy } from 'omai-engine/data'
import { mse } from 'omai-engine/losses'
import { fitAlgorithm, mlp, type Params, type Sequential, type TrainState } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { foldIn, keyFromPath, uniform, type Key } from 'omai-engine/random'
import { fromStorage, toFlat, type Tensor } from 'omai-engine/tensor'
import type { Algorithm } from 'omai-engine/trace'
import { castFan, castRay, freeCells, isFree, MAX_DISTANCE, type Pose, type World } from '../_shared/world'

export type Encoding = 'raw' | 'fourier'

export type Form = 'fan' | 'ray'

/** What the network outputs: the distance divided by the map size, or its logarithm. */
export type Target = 'distance' | 'log'

export type ModelOptions = {
  form: Form
  target: Target
  rays: number
  fov: number
  encoding: Encoding
  /** Octaves of the positional encoding: frequencies 2^0 … 2^(L−1). */
  octaves: number
  width: number
  depth: number
  learningRate: number
  batchSize: number
}

/** Distances are divided by this before fitting, so targets lie roughly in [0, 1]. */
export const distanceScale = (w: World) => Math.max(w.width, w.height)

/** Number of input features of the encoding. */
export const featureCount = (encoding: Encoding, octaves: number) => (encoding === 'raw' ? 4 : 6 * octaves)

/**
 * Write the features of a pose into `out` at `offset`. Positions are rescaled to u = x / width and v = y / height in
 * [0, 1]. Raw: (2u − 1, 2v − 1, cos θ, sin θ). Fourier: sin and cos of 2^k π u, 2^k π v and 2^k θ for k < L; integer
 * multiples of θ keep every feature periodic in the heading.
 */
export function encode(w: World, p: Pose, encoding: Encoding, octaves: number, out: Float64Array, offset: number) {
  const u = p.x / w.width
  const v = p.y / w.height
  if (encoding === 'raw') {
    out[offset] = 2 * u - 1
    out[offset + 1] = 2 * v - 1
    out[offset + 2] = Math.cos(p.theta)
    out[offset + 3] = Math.sin(p.theta)
    return
  }
  let j = offset
  for (let k = 0; k < octaves; k++) {
    const f = 2 ** k
    out[j++] = Math.sin(f * Math.PI * u)
    out[j++] = Math.cos(f * Math.PI * u)
    out[j++] = Math.sin(f * Math.PI * v)
    out[j++] = Math.cos(f * Math.PI * v)
    out[j++] = Math.sin(f * p.theta)
    out[j++] = Math.cos(f * p.theta)
  }
}

/** n poses drawn uniformly over the free floor (a free cell, then a point in it clear of walls) and headings. */
export function samplePoses(w: World, n: number, k: Key): Pose[] {
  const cells = freeCells(w)
  const poses: Pose[] = []
  // Points too close to a wall are skipped, so draw in rounds until there are enough.
  for (let round = 0; poses.length < n && round < 20; round++) {
    const d = toFlat(uniform(foldIn(k, round), [4 * n]))
    for (let i = 0; i < n && poses.length < n; i++) {
      const c = cells[Math.min(cells.length - 1, Math.floor(d[4 * i] * cells.length))]
      const x = c.x - 0.5 + d[4 * i + 1]
      const y = c.y - 0.5 + d[4 * i + 2]
      if (isFree(w, x, y, 0.1)) poses.push({ x, y, theta: Math.PI * (2 * d[4 * i + 3] - 1) })
    }
  }
  return poses
}

export type Dataset = { x: Tensor; y: Tensor }

const toTarget = (d: number, scale: number, t: Target) => (t === 'log' ? Math.log(d) : d / scale)
const fromTarget = (v: number, scale: number, t: Target) => (t === 'log' ? Math.exp(v) : v * scale)

/**
 * Features and scaled distances. Fan form: one row per pose, its R ray distances as the targets. Ray form: one row per
 * ray, the pose's heading replaced by the ray's absolute angle and its one distance as the target; a pose's fan is
 * then R rows.
 */
export function makeDataset(
  w: World,
  poses: Pose[],
  offsets: Float64Array,
  o: ModelOptions,
  perRay: Float64Array | null,
): Dataset {
  const F = featureCount(o.encoding, o.octaves)
  const scale = distanceScale(w)
  if (o.form === 'fan') {
    const R = offsets.length
    const xs = new Float64Array(poses.length * F)
    const ys = new Float64Array(poses.length * R)
    poses.forEach((p, i) => {
      encode(w, p, o.encoding, o.octaves, xs, i * F)
      castFan(w, p, offsets).forEach((h, r) => (ys[i * R + r] = toTarget(h.distance, scale, o.target)))
    })
    return { x: fromStorage(xs, [poses.length, F], 'float64'), y: fromStorage(ys, [poses.length, R], 'float64') }
  }
  const angles = perRay ?? Float64Array.of(0)
  const n = poses.length * angles.length
  const xs = new Float64Array(n * F)
  const ys = new Float64Array(n)
  let i = 0
  for (const p of poses)
    for (const a of angles) {
      const q = { ...p, theta: p.theta + a }
      encode(w, q, o.encoding, o.octaves, xs, i * F)
      ys[i++] = toTarget(castRay(w, q.x, q.y, q.theta).distance, scale, o.target)
    }
  return { x: fromStorage(xs, [n, F], 'float64'), y: fromStorage(ys, [n, 1], 'float64') }
}

/**
 * The network for these options: a ReLU MLP from the encoded input to R distances (fan form) or one (ray form), its
 * weights initialised from `key`.
 */
export function network(o: ModelOptions, key?: Key): Sequential {
  const F = featureCount(o.encoding, o.octaves)
  return mlp([F, ...Array.from({ length: o.depth }, () => o.width), o.form === 'fan' ? o.rays : 1], {
    ...(key === undefined ? {} : { key }),
  })
}

/** The keys of one world and seed: the initial weights, the training and held-out poses, the minibatch shuffles. */
const rootKey = (w: World, seed: number, part: string) => keyFromPath(0, 'neural-ray-casting', w.id, seed, part)

/** The initial weights, the same wherever they are drawn (the page and the training worker). */
export const initialParams = (w: World, o: ModelOptions, seed = 1): Params =>
  network(o, rootKey(w, seed, 'init')).params

export type Model = {
  net: Sequential
  /** Minibatch Adam on the training set, from the initial weights; it runs until the page stops it. */
  alg: Algorithm<TrainState>
  train: Dataset
  /** 200 training poses, each with its whole fan, for the training error. */
  trainCheck: Dataset
  /** 200 held-out poses, each with its whole fan (R rows in ray form). */
  test: Dataset
}

export function buildModel(w: World, offsets: Float64Array, o: ModelOptions, seed = 1): Model {
  // The same number of distances in both forms: 4000 fans of R rays, or 4000 R single rays.
  const poses = samplePoses(w, o.form === 'fan' ? 4000 : 4000 * offsets.length, rootKey(w, seed, 'train'))
  const train = makeDataset(w, poses, offsets, o, null)
  const trainCheck = makeDataset(w, poses.slice(0, 200), offsets, o, offsets)
  const test = makeDataset(w, samplePoses(w, 200, rootKey(w, seed, 'test')), offsets, o, offsets)
  const net = network(o, rootKey(w, seed, 'init'))
  const alg = fitAlgorithm(net, xy(train.x, train.y), {
    loss: mse,
    optimizer: adam({ learningRate: o.learningRate }),
    // No end: the worker steps it while the page says run.
    epochs: Infinity,
    batchSize: o.batchSize,
    key: rootKey(w, seed, 'run'),
  })
  return { net, alg, train, trainCheck, test }
}

/** The network's ray distances (unscaled) for the fan at one pose. */
export function predict(
  net: Sequential,
  w: World,
  params: Params,
  p: Pose,
  offsets: Float64Array,
  o: ModelOptions,
): Float64Array {
  const d = makeDataset(w, [p], offsets, o, offsets)
  const out = toFlat(net.apply(params, d.x))
  const scale = distanceScale(w)
  return Float64Array.from(out, (v) => Math.min(MAX_DISTANCE, Math.max(0.05, fromTarget(v, scale, o.target))))
}

/** Errors of the network's distances on a dataset: root mean square in cells, and the median relative error. */
export function errors(net: Sequential, w: World, params: Params, d: Dataset, o: ModelOptions) {
  const out = toFlat(net.apply(params, d.x))
  const y = toFlat(d.y)
  const scale = distanceScale(w)
  let s = 0
  const rel = new Float64Array(y.length)
  for (let i = 0; i < y.length; i++) {
    const truth = fromTarget(y[i], scale, o.target)
    const e = fromTarget(out[i], scale, o.target) - truth
    s += e * e
    rel[i] = Math.abs(e) / truth
  }
  rel.sort()
  const within = rel.findIndex((r) => r > 0.1)
  return {
    rmse: Math.sqrt(s / y.length),
    relative: rel[Math.floor(rel.length / 2)],
    /** Fraction of rays whose distance is within 10 % of the truth, so their wall slice is about the right height. */
    within10: (within < 0 ? rel.length : within) / rel.length,
  }
}
