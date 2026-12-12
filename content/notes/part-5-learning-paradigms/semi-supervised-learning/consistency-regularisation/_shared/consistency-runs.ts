import { generate } from 'omai-engine/data'
import { makeBlobs, moons } from 'omai-engine/datasets'
import { accuracyScore, recallScore } from 'omai-engine/metrics'
import type { Params } from 'omai-engine/nn'
import { keyFromPath, permutation } from 'omai-engine/random'
import { argmax, fromStorage, take, tensor, toArray, toFlat, type Tensor } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import {
  consistencyTraining,
  network,
  probabilities,
  type ConsistencyMethod,
  type ConsistencyProblem,
  type ConsistencyState,
  type Network,
} from './consistency-training'

export type { ConsistencyMethod, ConsistencyState, Network }

/** A few-label problem with its points as plain arrays for plotting. */
export type Problem = ConsistencyProblem & {
  truth: number[]
  /** Labelled points, as [x1, x2] rows. */
  labelled: [number, number][]
  /** Unlabelled points, as [x1, x2] rows. */
  unlabelled: [number, number][]
}

/**
 * The labelled set: `perClass` points of each class, the first of that class in one seeded permutation of all the
 * points (in permutation order); the rest are unlabelled, in their original order.
 */
function asProblem(x: Tensor, y: number[], perClass: number, classes: number, seed: number): Problem {
  const order = toFlat(permutation(keyFromPath(0, 'consistency/split', seed), y.length))
  const taken = new Array<number>(classes).fill(0)
  const chosen: number[] = []
  for (const i of order) {
    if (taken[y[i]] < perClass) {
      taken[y[i]]++
      chosen.push(i)
    }
  }
  const isLabelled = new Set(chosen)
  const rest = y.map((_, i) => i).filter((i) => !isLabelled.has(i))
  const rows = toArray(x) as number[][]
  const pick = (idx: number[]) => take(x, tensor(idx, { dtype: 'int32' }), 0)
  return {
    labelledX: pick(chosen),
    labelledY: chosen.map((i) => y[i]),
    unlabelledX: pick(rest),
    classes,
    truth: rest.map((i) => y[i]),
    labelled: chosen.map((i) => [rows[i][0], rows[i][1]]),
    unlabelled: rest.map((i) => [rows[i][0], rows[i][1]]),
  }
}

/** Two moons: 200 points with noise 0.1, 4 labelled points per class, the rest unlabelled. */
export function moonsProblem(seed: number): Problem {
  const d = generate(moons, {
    knobs: { n: 200, noise: 0.1, spacing: 'random' },
    key: keyFromPath(0, 'consistency/moons', seed),
  }).data
  return asProblem(d.x, toFlat(d.y), 4, 2, seed)
}

/** Three Gaussian blobs (sd 0.8, centres on a triangle of side 3), 2 labelled points per class. */
export function blobsProblem(sizes: readonly [number, number, number], seed: number): Problem {
  const d = makeBlobs(keyFromPath(0, 'consistency/blobs', seed), {
    centers: [
      [0, 0],
      [3, 0],
      [1.5, 2.6],
    ],
    counts: [...sizes],
    sd: 0.8,
  }).data
  return asProblem(d.x, toFlat(d.y), 2, 3, seed)
}

/** The classifier of every figure in the chapter: two hidden layers of 32 tanh units. */
export function classifier(classes: number): Network {
  return network(classes)
}

/** An evaluation grid over a box, with its points as a tensor for one forward pass. */
export type Grid = { xs: number[]; ys: number[]; points: Tensor }

export function grid(x: readonly [number, number], y: readonly [number, number], step: number): Grid {
  const count = (r: readonly [number, number]) => Math.round((r[1] - r[0]) / step) + 1
  const xs = Array.from({ length: count(x) }, (_, j) => x[0] + j * step)
  const ys = Array.from({ length: count(y) }, (_, i) => y[0] + i * step)
  return { xs, ys, points: tensor(ys.flatMap((b) => xs.map((a) => [a, b]))) }
}

/** The box and grid of the moons figures. */
export const MOONS_BOX = { x: [-1.5, 2.5] as const, y: [-1, 1.5] as const }
export const MOONS_GRID = grid(MOONS_BOX.x, MOONS_BOX.y, 0.08)
/** The box and grid of the blobs figures. */
export const BLOBS_BOX = { x: [-2.5, 5.5] as const, y: [-2.5, 5] as const }
export const BLOBS_GRID = grid(BLOBS_BOX.x, BLOBS_BOX.y, 0.15)

/** The arg max class of each row of n × K probabilities, row-major (ties go to the lower class). */
const classesOf = (p: Float64Array, classes: number): number[] =>
  toFlat(argmax(fromStorage(p, [p.length / classes, classes], 'float64'), 1))

/**
 * The field a figure paints: for two classes, P(class 1) − ½ (a diverging field whose zero contour is the boundary);
 * for more, the most probable class (a categorical field).
 */
export function field(net: Network, params: Params, g: Grid, classes: number): number[][] {
  const p = probabilities(net, params, g.points)
  const W = g.xs.length
  if (classes === 2) return g.ys.map((_, i) => g.xs.map((_, j) => p[2 * (i * W + j) + 1] - 0.5))
  const cls = classesOf(p, classes)
  return g.ys.map((_, i) => g.xs.map((_, j) => cls[i * W + j]))
}

/** Accuracy of the network's arg max on the unlabelled points against their true classes. */
export function accuracy(net: Network, params: Params, problem: Problem): number {
  const cls = classesOf(probabilities(net, params, problem.unlabelledX), problem.classes)
  return accuracyScore(problem.truth, cls).estimate.value
}

/** Per-class accuracy on the unlabelled points (each class's recall; NaN for a class with no unlabelled points). */
export function classAccuracy(net: Network, params: Params, problem: Problem): number[] {
  const cls = classesOf(probabilities(net, params, problem.unlabelledX), problem.classes)
  const labels = Array.from({ length: problem.classes }, (_, c) => c)
  const { breakdown } = recallScore(problem.truth, cls, { average: 'macro', labels, zeroDivision: NaN })
  return labels.map((c) => breakdown?.[String(c)] ?? NaN)
}

/** What a figure's training run needs. */
export type RunSetup = {
  problem: Problem
  method: ConsistencyMethod
  steps: number
  rate: number
  weight: number
  rampUp?: number
  weak: number
  strong: number
  batch?: number
  seed: number
  /** Steps between kept checkpoints. */
  every: number
}

/** A kept checkpoint: the step, its training state, and the accuracies of the student (and teacher). */
export type Checkpoint = {
  step: number
  state: ConsistencyState
  accuracy: number
  teacherAccuracy: number
}

/** Trains with `consistencyTraining` and yields a checkpoint every `every` steps, from step 0. */
export function* consistencyRun(s: RunSetup): Generator<Checkpoint> {
  const net = classifier(s.problem.classes)
  const alg = consistencyTraining(s.problem, {
    model: net,
    method: s.method,
    start: net.init(keyFromPath(0, 'consistency/init', s.seed)),
    weight: s.weight,
    rampUp: s.rampUp ?? 0,
    steps: s.steps,
    weak: s.weak,
    strong: s.strong,
    batch: s.batch,
    rate: s.rate,
  })
  for (const { t: k, state } of iterate(alg, { maxSteps: s.steps, key: keyFromPath(0, 'consistency/steps', s.seed) })) {
    if (k % s.every === 0 || k === s.steps || state.diverged) {
      yield {
        step: k,
        state,
        accuracy: accuracy(net, state.params, s.problem),
        teacherAccuracy: state.teacher ? accuracy(net, state.teacher, s.problem) : NaN,
      }
    }
  }
}

/** Points split by a per-point class (−1 drops a point), for one points set per class. */
export function byClass(points: readonly [number, number][], cls: ArrayLike<number>, c: number) {
  const x: number[] = []
  const y: number[] = []
  points.forEach((p, i) => {
    if (cls[i] === c) {
      x.push(p[0])
      y.push(p[1])
    }
  })
  return { x, y }
}

/** A circle of radius r around a centre, as a closed polyline. */
export function circle(centre: readonly [number, number], r: number, n = 48) {
  const x = Array.from({ length: n + 1 }, (_, k) => centre[0] + r * Math.cos((2 * Math.PI * k) / n))
  const y = Array.from({ length: n + 1 }, (_, k) => centre[1] + r * Math.sin((2 * Math.PI * k) / n))
  return { x, y }
}

export const percent = (v: number | undefined) =>
  v === undefined || !Number.isFinite(v) ? '…' : `${(100 * v).toFixed(1)}%`
