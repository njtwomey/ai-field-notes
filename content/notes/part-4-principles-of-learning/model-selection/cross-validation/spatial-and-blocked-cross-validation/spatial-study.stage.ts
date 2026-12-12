/**
 * The spatial cross-validation study of SpatialBlocks.tsx, run in the stage worker: for each replicate data set,
 * random, blocked and buffered cross-validation, NNDM leave-one-out and kNNDM of 5-nearest-neighbour regression,
 * beside the errors in the sampled square and in a new region, and the splits of the first data set for the map.
 *
 * NNDM leave-one-out and kNNDM come from cross-validation/_shared/spatial-splitters.ts (composed from engine calls
 * until omai-engine has them); their splits cross into omai's `crossValidate` as plain index pairs.
 */
import { knndm, nndmLeaveOneOut } from '../_shared/spatial-splitters'
import { multivariateNormal } from 'omai-engine/dists'
import { gram, rbfKernel } from 'omai-engine/kernels'
import { kNeighboursRegressor, requireVerb } from 'omai-engine/learn'
import {
  crossValidate,
  fromIndexPairs,
  groupKFold,
  kFold,
  type CrossValidateOptions,
  type Fold,
} from 'omai-engine/learn/model-selection'
import { meanSquaredError } from 'omai-engine/metrics'
import { Generator, keyFromPath } from 'omai-engine/random'
import { fromStorage, toFlat, zeros } from 'omai-engine/tensor'

/** Training points in the unit square, test points in the same square, test points in the square to its right (as in SpatialBlocks.tsx). */
const N_TRAIN = 150
const N_TEST = 200
const FOLDS = 5

/** The diagonal jitter that keeps the Gram matrix of the 550 locations factorable at the longest range. */
const JITTER = 1e-6

/**
 * One replicate: locations, three smooth fields drawn jointly from a Gaussian process over all locations (two
 * covariates and a residual), and the target y = z₁ + z₂²/2 + r + ε with ε ~ N(0, 0.5²). The fields are three draws
 * from N(0, K) with K the RBF Gram matrix of the locations; the same key gives the same standard normals, so the
 * fields move continuously as the range changes.
 */
function replicate(r: number, range: number, coords: boolean) {
  const key = (part: string) => keyFromPath(0, 'spatial-blocks', r, part)
  const total = N_TRAIN + 2 * N_TEST
  const loc = Float64Array.from(new Generator(key('loc')).uniform([total, 2], 0, 1).data)
  for (let i = N_TRAIN + N_TEST; i < total; i++) loc[2 * i] += 1
  const covariance = gram(rbfKernel({ lengthScale: range }), fromStorage(loc, [total, 2], 'float64'), {
    jitter: JITTER,
  })
  const fields = toFlat(multivariateNormal(zeros([total]), { covariance }).sample(key('fields'), [3]))
  const noise = new Generator(key('noise')).normal([total]).data
  const width = coords ? 4 : 2
  const rows = (from: number, count: number) => {
    const x = new Float64Array(count * width)
    const y = new Float64Array(count)
    for (let k = 0; k < count; k++) {
      const i = from + k
      const z1 = fields[i]
      const z2 = fields[total + i]
      const r = fields[2 * total + i]
      const f = coords ? [loc[2 * i], loc[2 * i + 1], z1, z2] : [z1, z2]
      x.set(f, k * width)
      y[k] = z1 + 0.5 * z2 * z2 + r + 0.5 * noise[i]
    }
    return { x: fromStorage(x, [count, width], 'float64'), y: fromStorage(y, [count], 'float64') }
  }
  return {
    loc,
    train: rows(0, N_TRAIN),
    same: rows(N_TRAIN, N_TEST),
    fresh: rows(N_TRAIN + N_TEST, N_TEST),
  }
}

/**
 * The block of each point on a grid of square cells of side `size` anchored at the origin: column + stride · row,
 * with the stride the number of columns the points span (points on the far edge join the last cell).
 */
function blockLabels(xy: readonly number[][], size: number): number[] {
  const columns = Math.floor(Math.max(...xy.map((p) => p[0])) / size) + 1
  const rows = Math.floor(Math.max(...xy.map((p) => p[1])) / size) + 1
  return xy.map(
    (p) => Math.min(Math.floor(p[0] / size), columns - 1) + columns * Math.min(Math.floor(p[1] / size), rows - 1),
  )
}

/**
 * Leave-one-out with a buffer: each point is tested by a model trained on the points farther than `radius` from it.
 * Radius 0 is ordinary leave-one-out.
 */
function bufferedLeaveOneOut(xy: readonly number[][], radius: number) {
  const pairs = xy.map((p, i): [number[], number[]] => [
    xy.flatMap((q, j) => (j !== i && Math.hypot(q[0] - p[0], q[1] - p[1]) > radius ? [j] : [])),
    [i],
  ])
  return fromIndexPairs(pairs)
}

/** A split as plain index lists. */
export interface PlainSplit {
  readonly train: number[]
  readonly test: number[]
}

/** What the study returns: the averaged errors and, for the first data set, the locations and the splits drawn. */
export interface SpatialStudy {
  readonly random: number
  readonly same: number
  readonly fresh: number
  readonly nndm: number
  readonly knndm: number
  readonly blocked: number[]
  readonly buffered: number[]
  readonly map: {
    readonly loc: number[]
    /** The first test fold of blocked CV at each block count of `blocks`. */
    readonly blockedTest: number[][]
    /** At each radius of `radii`, the split whose buffer removes the most training points. */
    readonly buffered: PlainSplit[]
  } | null
}

export interface SpatialStudyInput {
  readonly range: number
  readonly replicates: number
  readonly coords: boolean
  /** Blocks per side tried by blocked cross-validation. */
  readonly blocks: readonly number[]
  /** Buffer radii tried by buffered leave-one-out. */
  readonly radii: readonly number[]
}

const plain = (f: Fold): PlainSplit => ({ train: Array.from(f.train), test: Array.from(f.test) })

/** Run the study, reporting each replicate done. */
export function spatialStudy(input: SpatialStudyInput, progress: (fraction: number) => void): SpatialStudy {
  const { range, replicates, coords, blocks: BLOCKS, radii: RADII } = input
  const model = kNeighboursRegressor({ nNeighbors: 5, algorithm: 'kd-tree' })
  const sums = {
    random: 0,
    same: 0,
    fresh: 0,
    nndm: 0,
    knndm: 0,
    blocked: BLOCKS.map(() => 0),
    buffered: RADII.map(() => 0),
  }
  let map: SpatialStudy['map'] = null
  for (let r = 0; r < replicates; r++) {
    const d = replicate(r, range, coords)
    const at = (i: number) => [d.loc[2 * i], d.loc[2 * i + 1]]
    const xy = Array.from({ length: N_TRAIN }, (_, i) => at(i))
    const area = Array.from({ length: N_TEST }, (_, k) => at(N_TRAIN + N_TEST + k))
    const cv = (options: CrossValidateOptions) => {
      const run = crossValidate(model, d.train, {
        scoring: 'neg_mean_squared_error',
        key: keyFromPath(0, 'spatial-blocks', r, 'cv'),
        ...options,
      })
      return { mse: -run.mean.neg_mean_squared_error, folds: run.folds }
    }
    sums.random += cv({ cv: kFold(FOLDS, { shuffle: true }) }).mse / replicates
    const blocked = BLOCKS.map((b, j) => {
      const run = cv({ cv: groupKFold(FOLDS), groups: blockLabels(xy, 1 / b) })
      sums.blocked[j] += run.mse / replicates
      return run.folds
    })
    const buffer = RADII.map((radius, j) => {
      const run = cv({ cv: bufferedLeaveOneOut(xy, radius) })
      sums.buffered[j] += run.mse / replicates
      return run.folds
    })
    sums.nndm += cv({ cv: fromIndexPairs(nndmLeaveOneOut(xy, area, { minTrain: 0.5 })) }).mse / replicates
    const knndmKey = keyFromPath(0, 'spatial-blocks', r, 'knndm')
    sums.knndm += cv({ cv: fromIndexPairs(knndm(xy, area, { k: FOLDS, maxp: 0.5, key: knndmKey })) }).mse / replicates
    const predict = requireVerb(model.fit(d.train), 'predict', 'SpatialBlocks')
    sums.same += meanSquaredError(d.same.y, predict(d.same.x)).estimate.value / replicates
    sums.fresh += meanSquaredError(d.fresh.y, predict(d.fresh.x)).estimate.value / replicates
    if (r === 0)
      map = {
        loc: Array.from(d.loc),
        blockedTest: blocked.map((folds) => Array.from(folds[0]?.test ?? [])),
        buffered: buffer.map((folds) => plain(folds.reduce((a, b) => (b.train.length < a.train.length ? b : a)))),
      }
    progress((r + 1) / replicates)
  }
  return { ...sums, map }
}
