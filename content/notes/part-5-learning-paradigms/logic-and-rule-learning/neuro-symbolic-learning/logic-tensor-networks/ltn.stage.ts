/**
 * A Logic Tensor Network on two-dimensional points, in the stage worker. Three Gaussian blobs; a few points of the first
 * are labelled A and a few of the second B, and the third is unlabelled. Two predicates A(x) and B(x), each a small
 * network from omai-engine's `networkPredicate`, are trained by Adam to maximise the satisfaction of a knowledge base
 * built with `fuzzyTheory` (product t-norm, Reichenbach implication, p-mean error for "for all"). Returns about 40
 * frames of both predicates' truth over a grid and of each axiom's truth.
 */
import { generate } from 'omai-engine/data'
import { blobs } from 'omai-engine/datasets'
import { fuzzyTheory, fuzzyTheoryAlgorithm, networkPredicate, pMeanError } from 'omai-engine/logic'
import { smoothSolverConfig } from 'omai-engine/optim'
import { keyFromPath } from 'omai-engine/random'
import { sliceAxis, tensor, toArray, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'

export interface LtnInput {
  /** Labelled points per class. */
  readonly labelled: number
  readonly exclusion: boolean
  readonly coverage: boolean
  /** The exponent of the p-mean error that relaxes "for all". */
  readonly p: number
  readonly steps: number
  readonly rate: number
  readonly seed: number
}

export interface LtnResult {
  readonly input: LtnInput
  /** The points: coordinates, blob and role (0 labelled A, 1 labelled B, -1 unlabelled). */
  readonly x: number[]
  readonly y: number[]
  readonly blob: number[]
  readonly role: number[]
  /** Grid coordinates shared by both axes. */
  readonly axis: number[]
  readonly frames: number[]
  /** `[frame][row][column]` truth of A and of B on the grid, rows bottom-up. */
  readonly a: number[][][]
  readonly b: number[][][]
  readonly axioms: string[]
  /** `[axiom][frame]` truth of each axiom, and the aggregate satisfaction per frame. */
  readonly truth: number[][]
  readonly satisfaction: number[]
}

const N = 150
const HIDDEN = 16
const GRID = 31
const HALF = 4

/** Train the theory and record frames. */
export function trainLtn(input: LtnInput, progress: (fraction: number) => void): LtnResult {
  const data = generate(blobs, {
    knobs: { n: N, centers: 3, clusterStd: 0.6, layout: 'polygon', separation: 7 },
    key: keyFromPath(input.seed, 1),
  }).data
  const points = toArray(data.x) as number[][]
  const blob = Array.from(toFlat(data.y))
  const role = blob.map(() => -1)
  for (const c of [0, 1]) {
    let left = input.labelled
    blob.forEach((b, i) => {
      if (b === c && left > 0) {
        role[i] = c
        left -= 1
      }
    })
  }
  const pick = (c: number) => points.filter((_, i) => role[i] === c)
  const axioms: { name: string; formula: string }[] = [
    { name: 'labelled A points are A', formula: 'all a. A(a)' },
    { name: 'labelled B points are B', formula: 'all b. B(b)' },
  ]
  if (input.exclusion) axioms.push({ name: 'A implies not B', formula: 'all x. A(x) -> ~B(x)' })
  if (input.coverage) axioms.push({ name: 'every point is A or B', formula: 'all x. A(x) | B(x)' })
  const predicateA = networkPredicate([2], HIDDEN, keyFromPath(input.seed, 2))
  const predicateB = networkPredicate([2], HIDDEN, keyFromPath(input.seed, 3))
  const theory = fuzzyTheory({
    variables: { a: pick(0), b: pick(1), x: points },
    predicates: { A: predicateA, B: predicateB },
    axioms: axioms.map((a) => ({ formula: a.formula })),
    semantics: { forall: pMeanError(input.p) },
  })
  const algorithm = fuzzyTheoryAlgorithm(theory, {
    solver: smoothSolverConfig({ kind: 'gradient', optimiser: { kind: 'adam' }, learningRate: input.rate }),
    key: keyFromPath(input.seed, 4),
  })
  // The predicates' parameters are concatenated in name order, A then B.
  const axis = Array.from({ length: GRID }, (_, i) => -HALF + (2 * HALF * i) / (GRID - 1))
  const grid = tensor(axis.flatMap((v) => axis.map((u) => [u, v])))
  const field = (theta: number[], start: number, model: typeof predicateA) => {
    const values = Array.from(toFlat(model.truth(sliceAxis(tensor(theta), 0, start, start + model.size), [grid])))
    return axis.map((_, r) => values.slice(r * GRID, (r + 1) * GRID))
  }
  const stride = Math.max(1, Math.ceil(input.steps / 40))
  const frames: number[] = []
  const a: number[][][] = []
  const b: number[][][] = []
  const truth: number[][] = axioms.map(() => [])
  const satisfaction: number[] = []
  for (const step of iterate(algorithm, { key: keyFromPath(input.seed, 5), maxSteps: input.steps })) {
    if (step.t % stride !== 0 && step.t !== input.steps) continue
    const theta = Array.from((step.state as { x: ArrayLike<number> }).x)
    const s = theory.satisfaction(theta)
    const each = Array.from(toFlat(s.axioms))
    each.forEach((v, k) => truth[k]?.push(v))
    satisfaction.push(toFlat(s.total)[0] ?? Number.NaN)
    frames.push(step.t)
    a.push(field(theta, 0, predicateA))
    b.push(field(theta, predicateA.size, predicateB))
    progress(step.t / Math.max(1, input.steps))
  }
  return {
    input,
    x: points.map((p) => p[0] ?? 0),
    y: points.map((p) => p[1] ?? 0),
    blob,
    role,
    axis,
    frames,
    a,
    b,
    axioms: axioms.map((x) => x.name),
    truth,
    satisfaction,
  }
}
