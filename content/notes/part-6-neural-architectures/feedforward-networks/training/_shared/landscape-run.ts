/**
 * The loss-landscape study of the loss-landscape-and-mode-connectivity note, composed from engine calls: two moons
 * (`moons`), a small multilayer perceptron (`mlp`) trained twice by `fit` with minibatch Adam, either from two
 * random initialisations or from one shared run split after a number of epochs (different minibatch orders afterwards);
 * the loss along the straight segment between the two solutions (`interpolationSlice`, `barrier`); a quadratic
 * Bézier curve between them whose control point is trained to lower the mean loss along the curve (`fitBezierCurve`;
 * `bezierSlice` evaluates it); and a grid of losses (`slice2d`) over the plane through the two solutions and the control
 * point, or over two filter-normalised random directions around the first solution (`randomDirection`).
 */
import { generate, xy } from 'omai-engine/data'
import { moons } from 'omai-engine/datasets'
import { crossEntropy } from 'omai-engine/losses'
import { fit, mlp, type Params } from 'omai-engine/nn'
import {
  adam,
  barrier,
  bezierSlice,
  fitBezierCurve,
  interpolationSlice,
  randomDirection,
  slice2d,
} from 'omai-engine/optim'
import { foldIn, keyFromPath, type Key } from 'omai-engine/random'
import { mul, sub, sum, toFlat, treeLeaves, treeMap, type Value } from 'omai-engine/tensor'

export type Pairing = 'independent' | 'spawn'
export type View = 'plane' | 'random'

export interface LandscapeInput {
  /** Two random initialisations, or one run split after `spawnEpoch` epochs. */
  readonly pairing: Pairing
  readonly spawnEpoch: number
  readonly epochs: number
  /** Adam steps on the Bézier control point. */
  readonly curveSteps: number
  readonly view: View
  readonly seed: number
}

export interface LandscapeStudy {
  /** Grid coordinates and losses, rows bottom-up (row i at betas[i]). */
  readonly alphas: number[]
  readonly betas: number[]
  readonly losses: number[][]
  /** Positions in the grid's coordinates of the first solution, the second and the control point (plane view only). */
  readonly a: [number, number]
  readonly b?: [number, number]
  readonly c?: [number, number]
  /** The Bézier curve in the grid's coordinates (plane view only). */
  readonly curveX: number[]
  readonly curveY: number[]
  readonly ts: number[]
  readonly linear: number[]
  readonly curve: number[]
  readonly linearBarrier: number
  readonly curveBarrier: number
  readonly lossA: number
  readonly lossB: number
  /** Euclidean distance between the two solutions. */
  readonly distance: number
}

type LossFn = (p: unknown) => Value

const WIDTHS = [2, 16, 16, 2]
const TS = Array.from({ length: 41 }, (_, i) => i / 40)
const GRID = 31

const dot = (u: Params, v: Params) =>
  treeLeaves(treeMap((x: Value, y: Value) => sum(mul(x, y)), u, v)).reduce((s, x) => s + Number(toFlat(x)[0]), 0)

export function landscapeStudy(input: LandscapeInput, progress: (f: number) => void = () => {}): LandscapeStudy {
  const root = keyFromPath(0, 4400, input.seed)
  const data = generate(moons, { knobs: { n: 200, noise: 0.15, spacing: 'random' }, key: foldIn(root, 0) }).data
  const template = mlp(WIDTHS, { key: foldIn(root, 1) })
  const loss: LossFn = (p) => crossEntropy(template.apply(p as Params, data.x), data.y)

  const train = (initKey: Key, orderKey: Key, epochs: number, start?: Params): Params => {
    const model = mlp(WIDTHS, { key: initKey })
    if (start) model.setParams(start)
    if (epochs <= 0) return model.params
    return fit(model, xy(data.x, data.y), {
      loss: (logits, y) => crossEntropy(logits, y),
      optimizer: adam({ learningRate: 0.01 }),
      epochs,
      batchSize: 20,
      key: orderKey,
    }).params as Params
  }

  let thetaA: Params
  let thetaB: Params
  if (input.pairing === 'independent') {
    thetaA = train(foldIn(root, 10), foldIn(root, 20), input.epochs)
    progress(0.25)
    thetaB = train(foldIn(root, 11), foldIn(root, 21), input.epochs)
  } else {
    const k = Math.min(input.spawnEpoch, input.epochs)
    const trunk = train(foldIn(root, 10), foldIn(root, 20), k)
    progress(0.15)
    thetaA = train(foldIn(root, 10), foldIn(root, 22), input.epochs - k, trunk)
    progress(0.3)
    thetaB = train(foldIn(root, 10), foldIn(root, 23), input.epochs - k, trunk)
  }
  progress(0.45)
  const thetaC = fitBezierCurve(loss, thetaA, thetaB, {
    steps: input.curveSteps,
    optimizer: adam({ learningRate: 0.01 }),
    key: foldIn(root, 30),
  })
  progress(0.75)

  const linearSlice = interpolationSlice(loss, thetaA, thetaB, TS)
  const curveSlice = bezierSlice(loss, thetaA, thetaC, thetaB, TS)
  const d = treeMap((x: Value, y: Value) => sub(y, x), thetaA, thetaB)
  const distance = Math.sqrt(dot(d, d))

  let alphas: number[]
  let betas: number[]
  let d1: Params
  let d2: Params
  let geometry: Pick<LandscapeStudy, 'a' | 'b' | 'c' | 'curveX' | 'curveY'>
  if (input.view === 'plane') {
    // d1 = θ_B − θ_A; d2 = the part of θ_C − θ_A orthogonal to d1, so θ_C = θ_A + a·d1 + d2.
    const e = treeMap((x: Value, y: Value) => sub(y, x), thetaA, thetaC)
    const along = dot(e, d) / Math.max(dot(d, d), 1e-30)
    const off = treeMap((x: Value, y: Value) => sub(x, mul(y, along)), e, d)
    // With an untrained control point θ_C lies on the segment; a random direction then spans the plane's second axis.
    const flat = dot(off, off) < 1e-12 * Math.max(dot(d, d), 1e-30)
    const scale = flat ? 0 : 1
    d1 = d
    d2 = flat
      ? (() => {
          const r = randomDirection(thetaA, foldIn(root, 42), { mode: 'none' })
          const s = distance / Math.sqrt(Math.max(dot(r, r), 1e-30))
          return treeMap((x: Value) => mul(x, s), r)
        })()
      : off
    // The grid covers both ends and the control point with a margin.
    const lo = Math.min(-0.35, along - 0.25)
    const hi = Math.max(1.35, along + 0.25)
    alphas = Array.from({ length: GRID }, (_, i) => lo + ((hi - lo) * i) / (GRID - 1))
    betas = Array.from({ length: GRID }, (_, i) => -0.5 + (1.8 * i) / (GRID - 1))
    geometry = {
      a: [0, 0],
      b: [1, 0],
      c: [along, scale],
      curveX: TS.map((t) => 2 * t * (1 - t) * along + t * t),
      curveY: TS.map((t) => scale * 2 * t * (1 - t)),
    }
  } else {
    d1 = randomDirection(thetaA, foldIn(root, 40))
    d2 = randomDirection(thetaA, foldIn(root, 41))
    alphas = Array.from({ length: GRID }, (_, i) => -1 + (2 * i) / (GRID - 1))
    betas = alphas
    geometry = { a: [0, 0], curveX: [], curveY: [] }
  }
  const grid = slice2d(loss, thetaA, d1, d2, alphas, betas)
  const flat = Array.from(toFlat(grid.losses), Number)
  // slice2d's losses are [alphas, betas]; the heatmap wants rows of betas.
  const losses = betas.map((_, j) => alphas.map((_, i) => flat[i * betas.length + j] ?? Number.NaN))
  progress(1)

  return {
    alphas,
    betas,
    losses,
    ...geometry,
    ts: TS,
    linear: Array.from(toFlat(linearSlice.losses), Number),
    curve: Array.from(toFlat(curveSlice.losses), Number),
    linearBarrier: barrier(linearSlice),
    curveBarrier: barrier(curveSlice),
    lossA: Number(toFlat(linearSlice.losses)[0]),
    lossB: Number(toFlat(linearSlice.losses)[TS.length - 1]),
    distance,
  }
}
