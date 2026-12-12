/**
 * The study of the self-supervised comparison example, composed from engine calls. The data have a planted structure:
 * each point belongs to one of six clusters of a two-dimensional content variable z, arranged on a circle, and its class
 * is the cluster index modulo three, so opposite clusters share a class and no line separates the classes in z. A
 * four-dimensional nuisance variable n has a large spread. Both are mixed by a fixed random matrix into 16 observed
 * coordinates, with a little noise. Two views of a point share z (up to a small jitter) and draw n afresh, which is
 * what the augmentations of image methods do to colour and crop.
 *
 * Four methods train the same encoder (`mlp`, 16 → 32 → 16, ReLU) for the same number of Adam steps on the same
 * batches: SimCLR (`ntXent` on a projection head), BYOL (a projection head and a predictor against a moving-average
 * target, `incrementalUpdate`), DINO (a prototype head, a moving-average teacher with centring and sharpening, and
 * `crossEntropy` with probability targets) and a masked autoencoder (half the coordinates of one view hidden, the clean
 * point reconstructed by an MLP decoder, `mse` on the hidden coordinates). Each encoder, the raw coordinates and the
 * untrained encoder are scored on held-out points: a ridge linear probe for the class (`linearModel`), a 5-nearest-
 * neighbour classifier on cosine distance (`kNeighboursClassifier`), the R² of a ridge regression for the nuisance
 * (`r2Score`), and the effective rank of the embeddings (`svdvals`).
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { kNeighboursClassifier } from 'omai-engine/learn'
import { linearModel } from 'omai-engine/linear'
import { crossEntropy, ntXent } from 'omai-engine/losses'
import { r2Score } from 'omai-engine/metrics'
import { functional, mlp, type Params } from 'omai-engine/nn'
import { pca } from 'omai-engine/decomposition'
import { svdvals } from 'omai-engine/numerics/linalg'
import { adam, applyUpdates, incrementalUpdate } from 'omai-engine/optim'
import { foldIn, keyFromPath, normal, randint, type Key } from 'omai-engine/random'
import {
  add,
  concat,
  div,
  mean,
  mul,
  softmax,
  sqrt,
  square,
  sub,
  sum,
  tensor,
  toArray,
  toFlat,
  type Value,
} from 'omai-engine/tensor'

/** The number of clusters of the content variable and of classes (opposite clusters share a class). */
export const CLUSTERS = 6
export const CLASSES = 3
const CONTENT = 2
const NUISANCE = 4
const OBSERVED = 16
const EMBEDDING = 16
const HIDDEN = 32
/** Training and held-out points. */
export const TRAIN = 480
export const TEST = 240
/** Points per training step. */
export const BATCH = 48
const RADIUS = 2
const SPREAD = 0.3
const VIEW_JITTER = 0.15
const OBSERVATION_NOISE = 0.1
const PROTOTYPES = 16
/** The moving-average rate of the BYOL target and the DINO teacher. */
export const MOMENTUM = 0.99
const STUDENT_TEMPERATURE = 0.1
const TEACHER_TEMPERATURE = 0.04
const CONTRASTIVE_TEMPERATURE = 0.2
const MASKED_SHARE = 0.5
const PENALTY = 1e-2

/** The methods in the order they are drawn. */
export const METHODS = ['raw coordinates', 'untrained encoder', 'SimCLR', 'BYOL', 'DINO', 'masked autoencoder'] as const
export type MethodName = (typeof METHODS)[number]

/** The input of {@link compareSelfSupervised}. */
export interface ComparisonInput {
  /** The standard deviation of each nuisance coordinate. */
  readonly nuisance: number
  readonly steps: number
  readonly learningRate: number
  readonly seed: number
}

/** The scores of one representation on the held-out points. */
export interface MethodScore {
  readonly name: MethodName
  /** Ridge linear-probe accuracy for the class. */
  readonly linear: number
  /** 5-nearest-neighbour accuracy for the class, on cosine distance. */
  readonly knn: number
  /** R² of a ridge regression from the representation to the nuisance, averaged over its coordinates. */
  readonly nuisanceR2: number
  /** exp of the entropy of the normalised singular values of the centred embeddings (RankMe). */
  readonly effectiveRank: number
  /** Encoder forward passes per training example per step (0 for the baselines). */
  readonly passes: number
  /** The final training loss (NaN for the baselines). */
  readonly loss: number
  /** The first two principal components of the held-out embeddings, for a scatter. */
  readonly projection: { x: number[]; y: number[] }
}

/** A finished comparison. */
export interface ComparisonResult {
  readonly input: ComparisonInput
  readonly scores: MethodScore[]
  /** The class of each held-out point, for colouring the scatter. */
  readonly testClass: number[]
}

interface Dataset {
  readonly x: number[][]
  readonly content: number[][]
  readonly nuisance: number[][]
  readonly cls: number[]
}

/** Draw points: clusters of the content variable, nuisance and observation noise, mixed into 16 coordinates. */
function makeData(key: Key, n: number, mixing: number[][], sd: number): Dataset {
  const cluster = toFlat(randint(foldIn(key, 0), [n], 0, CLUSTERS)) as number[]
  const jitter = toArray(normal(foldIn(key, 1), [n, CONTENT])) as number[][]
  const content = cluster.map((k, i) => {
    const angle = (2 * Math.PI * k) / CLUSTERS
    return [RADIUS * Math.cos(angle) + SPREAD * jitter[i]![0]!, RADIUS * Math.sin(angle) + SPREAD * jitter[i]![1]!]
  })
  const nuisance = (toArray(normal(foldIn(key, 2), [n, NUISANCE])) as number[][]).map((r) => r.map((v) => sd * v))
  return {
    x: observe(foldIn(key, 3), content, nuisance, mixing),
    content,
    nuisance,
    cls: cluster.map((k) => k % CLASSES),
  }
}

/** Mix content and nuisance into the observed coordinates and add observation noise. */
function observe(key: Key, content: number[][], nuisance: number[][], mixing: number[][]): number[][] {
  const noise = toArray(normal(key, [content.length, OBSERVED])) as number[][]
  return content.map((z, i) => {
    const latent = [...z, ...nuisance[i]!]
    return mixing.map(
      (row, j) => row.reduce((s, m, l) => s + m * (latent[l] ?? 0), 0) + OBSERVATION_NOISE * noise[i]![j]!,
    )
  })
}

/** A view of each point: the content jittered slightly, the nuisance drawn afresh. */
function view(key: Key, data: Dataset, rows: number[], mixing: number[][], sd: number): number[][] {
  const jitter = toArray(normal(foldIn(key, 0), [rows.length, CONTENT])) as number[][]
  const content = rows.map((r, i) => data.content[r]!.map((v, d) => v + VIEW_JITTER * jitter[i]![d]!))
  const nuisance = (toArray(normal(foldIn(key, 1), [rows.length, NUISANCE])) as number[][]).map((r) =>
    r.map((v) => sd * v),
  )
  return observe(foldIn(key, 2), content, nuisance, mixing)
}

const unit = (v: Value): Value => div(v, sqrt(add(sum(square(v), -1, true), 1e-12)))

/** Score a representation of the training and held-out points. */
function score(
  name: MethodName,
  train: number[][],
  test: number[][],
  data: { train: Dataset; test: Dataset },
  passes: number,
  loss: number,
): MethodScore {
  const d = train[0]?.length ?? 0
  const mu = Array.from({ length: d }, (_, j) => train.reduce((s, r) => s + (r[j] ?? 0), 0) / train.length)
  const sd = Array.from(
    { length: d },
    (_, j) => Math.sqrt(train.reduce((s, r) => s + ((r[j] ?? 0) - (mu[j] ?? 0)) ** 2, 0) / train.length) + 1e-8,
  )
  const z = (rows: number[][]) => rows.map((r) => r.map((v, j) => (v - (mu[j] ?? 0)) / (sd[j] ?? 1)))
  const ztr = z(train)
  const zte = z(test)
  const classScores = Array.from(
    { length: CLASSES },
    (_, c) =>
      toFlat(
        linearModel({ family: 'gaussian', alpha: PENALTY })
          .fit({ x: ztr, y: data.train.cls.map((k) => (k === c ? 1 : 0)) })
          .predict(zte),
      ) as number[],
  )
  const linear =
    zte.reduce((hits, _, i) => {
      let best = 0
      for (let c = 1; c < CLASSES; c++) if ((classScores[c]![i] ?? 0) > (classScores[best]![i] ?? 0)) best = c
      return hits + (best === data.test.cls[i] ? 1 : 0)
    }, 0) / zte.length
  const knnPred = toFlat(
    kNeighboursClassifier({ nNeighbors: 5, metric: 'cosine' }).fit({ x: ztr, y: data.train.cls }).predict(zte),
  ) as number[]
  const knn = knnPred.reduce((h, p, i) => h + (p === data.test.cls[i] ? 1 : 0), 0) / knnPred.length
  const r2 = Array.from({ length: NUISANCE }, (_, j) => {
    const target = data.test.nuisance.map((r) => r[j] ?? 0)
    const fitted = linearModel({ family: 'gaussian', alpha: PENALTY }).fit({
      x: ztr,
      y: data.train.nuisance.map((r) => r[j] ?? 0),
    })
    return Math.max(0, r2Score(target, toFlat(fitted.predict(zte)) as number[]).estimate.value)
  })
  const centred = test.map((r) => r.map((v, j) => v - (mu[j] ?? 0)))
  const sv = toFlat(svdvals(tensor(centred))) as number[]
  const total = sv.reduce((a, v) => a + v, 0)
  const effectiveRank = Math.exp(-sv.reduce((a, v) => (v > 0 ? a + (v / total) * Math.log(v / total) : a), 0))
  const plane = toArray(pca.with({ nComponents: 2 }).fit({ x: zte }).transform(zte)) as number[][]
  const projection = { x: plane.map((r) => r[0] ?? 0), y: plane.map((r) => r[1] ?? 0) }
  return {
    name,
    linear,
    knn,
    nuisanceR2: r2.reduce((a, v) => a + v, 0) / r2.length,
    effectiveRank,
    passes,
    loss,
    projection,
  }
}

/** Train one method and return its encoder's embeddings of the training and held-out points. */
function trainMethod(
  method: 'SimCLR' | 'BYOL' | 'DINO' | 'masked autoencoder',
  input: ComparisonInput,
  data: { train: Dataset; test: Dataset },
  mixing: number[][],
  root: Key,
  progress: (fraction: number) => void,
): { train: number[][]; test: number[][]; loss: number } {
  const { steps, learningRate, nuisance } = input
  // Every method starts from the same encoder and sees the same batches and views.
  const encoder = functional(mlp([OBSERVED, HIDDEN, EMBEDDING]))
  const projector = functional(mlp([EMBEDDING, HIDDEN, 8]))
  const predictor = functional(mlp([8, HIDDEN, 8]))
  const prototypes = functional(mlp([EMBEDDING, HIDDEN, PROTOTYPES]))
  const decoder = functional(mlp([EMBEDDING, HIDDEN, OBSERVED]))
  let params: Record<string, Params> = { encoder: encoder.init(foldIn(root, 1)) }
  if (method === 'SimCLR' || method === 'BYOL') params.projector = projector.init(foldIn(root, 2))
  if (method === 'BYOL') params.predictor = predictor.init(foldIn(root, 3))
  if (method === 'DINO') params.prototypes = prototypes.init(foldIn(root, 4))
  if (method === 'masked autoencoder') params.decoder = decoder.init(foldIn(root, 5))
  let target = params
  let centre = new Array<number>(PROTOTYPES).fill(0)
  const opt = adam({ learningRate })
  let state = opt.init(params)
  let last = Number.NaN
  const labels = tensor([...Array(BATCH).keys(), ...Array(BATCH).keys()], { dtype: 'int32' })
  for (let step = 1; step <= steps; step++) {
    const k = foldIn(root, 10_000 + step)
    const rows = toFlat(randint(foldIn(k, 0), [BATCH], 0, TRAIN)) as number[]
    const a = tensor(view(foldIn(k, 1), data.train, rows, mixing, nuisance))
    const b = tensor(view(foldIn(k, 2), data.train, rows, mixing, nuisance))
    let loss: (p: Record<string, Params>) => Value
    if (method === 'SimCLR') {
      const embed = (p: Record<string, Params>, v: Value) => projector.apply(p.projector!, encoder.apply(p.encoder!, v))
      loss = (p) => ntXent(concat([embed(p, a), embed(p, b)], 0), labels, { temperature: CONTRASTIVE_TEMPERATURE })
    } else if (method === 'BYOL') {
      const targetOf = (v: Value) => unit(projector.apply(target.projector!, encoder.apply(target.encoder!, v)))
      const ta = targetOf(a)
      const tb = targetOf(b)
      const online = (p: Record<string, Params>, v: Value) =>
        unit(predictor.apply(p.predictor!, projector.apply(p.projector!, encoder.apply(p.encoder!, v))))
      loss = (p) => mean(add(sum(square(sub(online(p, a), tb)), -1), sum(square(sub(online(p, b), ta)), -1)))
    } else if (method === 'DINO') {
      const la = prototypes.apply(target.prototypes!, encoder.apply(target.encoder!, a))
      const lb = prototypes.apply(target.prototypes!, encoder.apply(target.encoder!, b))
      const c = tensor([centre])
      const pa = softmax(div(sub(la, c), TEACHER_TEMPERATURE), -1)
      const pb = softmax(div(sub(lb, c), TEACHER_TEMPERATURE), -1)
      const student = (p: Record<string, Params>, v: Value) =>
        div(prototypes.apply(p.prototypes!, encoder.apply(p.encoder!, v)), STUDENT_TEMPERATURE)
      loss = (p) => mul(add(crossEntropy(student(p, b), pa), crossEntropy(student(p, a), pb)), 0.5)
      const batchMean = toFlat(mean(concat([la, lb], 0), 0)) as number[]
      centre = centre.map((v, j) => 0.9 * v + 0.1 * (batchMean[j] ?? 0))
    } else {
      const hide = (toFlat(randint(foldIn(k, 3), [BATCH, OBSERVED], 0, 1_000_000)) as number[]).map((u) =>
        u < MASKED_SHARE * 1_000_000 ? 1 : 0,
      )
      const mask = tensor(Array.from({ length: BATCH }, (_, i) => hide.slice(i * OBSERVED, (i + 1) * OBSERVED)))
      const clean = tensor(
        observe(
          foldIn(k, 4),
          rows.map((r) => data.train.content[r]!),
          rows.map((r) => data.train.nuisance[r]!),
          mixing,
        ),
      )
      const visible = mul(clean, sub(1, mask))
      loss = (p) =>
        div(
          sum(mul(square(sub(decoder.apply(p.decoder!, encoder.apply(p.encoder!, visible)), clean)), mask)),
          add(sum(mask), 1),
        )
    }
    const { value, grad } = valueAndGrad(loss)(params)
    const u = opt.update(grad, state, params)
    state = u.state
    params = applyUpdates(params, u.updates) as Record<string, Params>
    if (method === 'BYOL' || method === 'DINO')
      target = incrementalUpdate(params, target, 1 - MOMENTUM) as Record<string, Params>
    last = toFlat(value)[0] as number
    progress(step / steps)
  }
  const embed = (rows: number[][]) => toArray(encoder.apply(params.encoder!, tensor(rows))) as number[][]
  return { train: embed(data.train.x), test: embed(data.test.x), loss: last }
}

/** Encoder forward passes per example per step: two views for the joint-embedding methods (twice for a target), one for the masked autoencoder. */
const PASSES: Record<MethodName, number> = {
  'raw coordinates': 0,
  'untrained encoder': 0,
  SimCLR: 2,
  BYOL: 4,
  DINO: 4,
  'masked autoencoder': 1,
}

/** Run the comparison. */
export function compareSelfSupervised(
  input: ComparisonInput,
  progress: (fraction: number) => void = () => {},
): ComparisonResult {
  const root = keyFromPath(input.seed, 13)
  const mixing = (toArray(normal(foldIn(root, 0), [OBSERVED, CONTENT + NUISANCE])) as number[][]).map((r) =>
    r.map((v) => v / Math.sqrt(CONTENT + NUISANCE)),
  )
  const data = {
    train: makeData(foldIn(root, 1), TRAIN, mixing, input.nuisance),
    test: makeData(foldIn(root, 2), TEST, mixing, input.nuisance),
  }
  const scores: MethodScore[] = [score('raw coordinates', data.train.x, data.test.x, data, 0, Number.NaN)]
  const encoder = functional(mlp([OBSERVED, HIDDEN, EMBEDDING]))
  const untrained = encoder.init(foldIn(foldIn(root, 3), 1))
  const embed0 = (rows: number[][]) => toArray(encoder.apply(untrained, tensor(rows))) as number[][]
  scores.push(score('untrained encoder', embed0(data.train.x), embed0(data.test.x), data, 0, Number.NaN))
  const trained = ['SimCLR', 'BYOL', 'DINO', 'masked autoencoder'] as const
  trained.forEach((method, m) => {
    const out = trainMethod(method, input, data, mixing, foldIn(root, 3), (f) => progress((m + f) / trained.length))
    scores.push(score(method, out.train, out.test, data, PASSES[method], out.loss))
  })
  return { input, scores, testClass: data.test.cls }
}
