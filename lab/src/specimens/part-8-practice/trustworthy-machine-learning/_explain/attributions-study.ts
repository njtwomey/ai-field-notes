/**
 * The attribution specimens' computations (omai-engine/explain), run in `attributions.worker.ts`: noise images (or
 * sequences) of which class 1 carries a planted motif, eight attribution maps of the network's logit for one input,
 * deletion and insertion curves, and the model and data randomisation sanity checks (Adebayo et al. 2018).
 */
import { asGenerated, withLabelNoise, xyClasses } from 'omai-engine/data'
import {
  deepLift,
  deletionCurve,
  expectedGradients,
  explanationSimilarity,
  integratedGradients,
  localisation,
  modelRandomisationTest,
  occlusion,
  smoothGrad,
  targetGradient,
  type DeepLiftLayer,
} from 'omai-engine/explain'
import { linear, relu } from 'omai-engine/nn'
import { foldIn, keyFromPath, normal, randint } from 'omai-engine/random'
import { asTensor, tensor, toArray, toFlat, type Tensor, type TensorLike } from 'omai-engine/tensor'
import { mlpModel, mlpProbability, type Mlp, type MlpData } from './network'

export type Kind = 'image' | 'sequence'

/** The input's shape: 8 × 8 images or length-32 sequences (one row). */
export const shapeOf = (kind: Kind): [number, number] => (kind === 'image' ? [8, 8] : [1, 32])

/** The motif's cells, offsets from its anchor: a 3 × 3 plus, or a five-step bump. */
const MOTIF: Record<Kind, { cells: [number, number][]; size: [number, number] }> = {
  image: {
    cells: [
      [0, 1],
      [1, 0],
      [1, 1],
      [1, 2],
      [2, 1],
    ],
    size: [3, 3],
  },
  sequence: {
    cells: [0, 1, 2, 3, 4].map((c): [number, number] => [0, c]),
    size: [1, 5],
  },
}

/** The motif mask of an anchor (flat, row-major). */
export function motifMask(kind: Kind, anchor: number): boolean[] {
  const [h, w] = shapeOf(kind)
  const { size } = MOTIF[kind]
  const r0 = Math.floor(anchor / (w - size[1] + 1))
  const c0 = anchor % (w - size[1] + 1)
  const mask = new Array<boolean>(h * w).fill(false)
  for (const [r, c] of MOTIF[kind].cells) mask[(r0 + r) * w + (c0 + c)] = true
  return mask
}

export type PlantedData = MlpData & { anchor: number[] }

/**
 * n inputs of Gaussian noise (sd `noise`); every other one (class 1) carries the motif, height 1.2, at a uniformly
 * drawn place. `anchor` is the motif's place (−1 for class 0).
 */
export function plantedData(kind: Kind, n: number, noise: number, seed: number, stream: string): PlantedData {
  const [h, w] = shapeOf(kind)
  const d = h * w
  const { size } = MOTIF[kind]
  const places = (h - size[0] + 1) * (w - size[1] + 1)
  const key = keyFromPath(seed, 'lab/explain/planted', kind, stream)
  const z = toFlat(normal(foldIn(key, 0), [n, d]))
  const at = toFlat(randint(foldIn(key, 1), [n], 0, places))
  const x: number[][] = []
  const y: number[] = []
  const anchor: number[] = []
  for (let i = 0; i < n; i++) {
    const row = Array.from({ length: d }, (_, j) => noise * (z[i * d + j] ?? 0))
    const label = i % 2
    const a = label === 1 ? (at[i] ?? 0) : -1
    if (label === 1) motifMask(kind, a).forEach((m, j) => m && (row[j] = (row[j] ?? 0) + 1.2))
    x.push(row)
    y.push(label)
    anchor.push(a)
  }
  return { x, y, anchor }
}

/** The same rows with every label flipped with probability ½, so labels carry nothing about the inputs. */
export function randomLabels(data: MlpData, seed: number): MlpData {
  const noisy = withLabelNoise(asGenerated(xyClasses(data.x, data.y)), {
    rate: 0.5,
    key: keyFromPath(seed, 'lab/explain/planted', 'random-labels'),
  })
  return { x: data.x, y: Array.from(toFlat(noisy.data.y)) }
}

export const METHOD_KEYS = ['gradient', 'gxi', 'ig', 'smooth', 'deeplift', 'expected', 'occlusion', 'random'] as const
export type MethodKey = (typeof METHOD_KEYS)[number]
export type Maps = Record<MethodKey, number[]>

/** The network as DeepLIFT layers: each linear map, then ReLU between them. */
const deepLiftLayers = (net: Mlp): DeepLiftLayer[] =>
  net.layers.flatMap((l, i): DeepLiftLayer[] => [
    { fn: (v) => linear(v, tensor(l.w), tensor(l.b)) },
    ...(i < net.layers.length - 1 ? [{ fn: relu, nonlinear: true }] : []),
  ])

/** P(class 1) of each row (for the deletion curves, so every curve lies in [0, 1]). */
const probability = (net: Mlp) => (x: TensorLike) => tensor(mlpProbability(net, toArray(asTensor(x)) as number[][]))

/** Every method's attribution of the network's logit at x, from `baseline` (and `background` for expected gradients). */
export function attribute(
  net: Mlp,
  x: readonly number[],
  baseline: readonly number[],
  background: readonly (readonly number[])[],
  kind: Kind,
  seed: string,
): Maps {
  const model = mlpModel(net)
  const row = [[...x]]
  const flat = (t: Tensor) => Array.from(toFlat(t))
  const gradient = flat(targetGradient(model, row, 0))
  const [h, w] = shapeOf(kind)
  const key = (name: string) => keyFromPath(0, 'lab/explain/attribute', name, seed)
  return {
    gradient,
    gxi: gradient.map((g, i) => g * ((x[i] ?? 0) - (baseline[i] ?? 0))),
    ig: flat(integratedGradients(model, row, { baseline: [...baseline], nSteps: 32 }).attributions),
    smooth: flat(smoothGrad(model, row, { nSamples: 32, stdev: 0.3, key: key('smooth') })),
    deeplift: flat(deepLift(deepLiftLayers(net), row, { baseline: [[...baseline]] })),
    expected: flat(
      expectedGradients(
        model,
        row,
        background.map((r) => [...r]),
        { nSamples: 128, key: key('expected') },
      ),
    ),
    occlusion: (
      occlusion((z) => tensor(toArray(model(z)) as number[][]), row, {
        shape: kind === 'image' ? [h, w] : [w],
        window: kind === 'image' ? [2, 2] : [3],
        baseline: [...baseline],
      })[0] ?? []
    ).map(Number),
    random: flat(normal(key('random'), [x.length])),
  }
}

/** Each map's share of absolute attribution on the motif's cells. */
export const motifShare = (map: readonly number[], mask: readonly boolean[]) =>
  localisation(
    map.map((v) => Math.abs(v)),
    [...mask],
  ).mass

export type ExplainInput = {
  net: Mlp
  x: number[]
  baseline: number[]
  background: number[][]
  kind: Kind
  index: number
}

// ── Deletion and insertion ───────────────────────────────────────────────────────────────────────────────────────────

export type DeletionInput = ExplainInput & {
  job: 'deletion'
  mode: 'deletion' | 'insertion'
  maps: Maps
  /** Also average the area over these class-1 test inputs (empty: this input only). */
  others: number[][]
}
export type DeletionResult = {
  fractions: number[]
  curves: Record<MethodKey, number[]>
  areas: Record<MethodKey, number>
  averaged: boolean
}

export function deletion(input: DeletionInput, progress?: (f: number) => void): DeletionResult {
  const predict = probability(input.net)
  const steps = Math.min(33, input.x.length + 1)
  const curveOf = (x: readonly number[], map: readonly number[]) =>
    deletionCurve(predict, [[...x]], [[...map]], { mode: input.mode, baseline: [...input.baseline], steps })
  const one = Object.fromEntries(METHOD_KEYS.map((k) => [k, curveOf(input.x, input.maps[k])])) as Record<
    MethodKey,
    ReturnType<typeof curveOf>
  >
  const areas = Object.fromEntries(METHOD_KEYS.map((k) => [k, one[k].auc[0] ?? Number.NaN])) as Record<
    MethodKey,
    number
  >
  if (input.others.length > 0) {
    const sums = Object.fromEntries(METHOD_KEYS.map((k) => [k, 0])) as Record<MethodKey, number>
    input.others.forEach((xi, r) => {
      const maps = attribute(input.net, xi, input.baseline, input.background, input.kind, `avg-${r}`)
      for (const k of METHOD_KEYS) sums[k] += (curveOf(xi, maps[k]).auc[0] ?? 0) / input.others.length
      progress?.((r + 1) / input.others.length)
    })
    Object.assign(areas, sums)
  }
  return {
    fractions: [...(one.gradient.fractions ?? [])],
    curves: Object.fromEntries(METHOD_KEYS.map((k) => [k, [...(one[k].curves[0] ?? [])]])) as Record<
      MethodKey,
      number[]
    >,
    areas,
    averaged: input.others.length > 0,
  }
}

// ── Sanity checks ────────────────────────────────────────────────────────────────────────────────────────────────────

export type SanityInput = ExplainInput & { job: 'sanity'; randomNet: Mlp | null; seed: number }
export type SanityResult = {
  /** Per method: similarity with the original after 0, 1, … layers re-initialised from the top. */
  cascade: Record<MethodKey, number[]>
  /** Per method: similarity with the same network trained on random labels. */
  data: Record<MethodKey, number> | null
  layers: number
}

/** Each layer packed as one tensor [out, in + 1] (the weights, then the bias as the last column). */
const pack = (net: Mlp) => net.layers.map((l) => l.w.map((r, o) => [...r, l.b[o] ?? 0]))
const unpack = (params: readonly Tensor[], activation: Mlp['activation']): Mlp => ({
  activation,
  layers: params.map((p) => {
    const rows = toArray(p) as number[][]
    return { w: rows.map((r) => r.slice(0, -1)), b: rows.map((r) => r[r.length - 1] ?? 0) }
  }),
})

export function sanity(input: SanityInput, progress?: (f: number) => void): SanityResult {
  const original = attribute(input.net, input.x, input.baseline, input.background, input.kind, `${input.index}`)
  const abs = (m: readonly number[]) => m.map((v) => Math.abs(v))
  const cascade = {} as Record<MethodKey, number[]>
  METHOD_KEYS.forEach((k, j) => {
    const test = modelRandomisationTest(
      (params) =>
        attribute(
          unpack(params, input.net.activation),
          input.x,
          input.baseline,
          input.background,
          input.kind,
          `${input.index}`,
        )[k],
      pack(input.net),
      { order: 'cascading', key: keyFromPath(input.seed, 'lab/explain/sanity', k) },
    )
    cascade[k] = [explanationSimilarity(abs(original[k]), abs(original[k])), ...test.similarity]
    progress?.((j + 1) / (METHOD_KEYS.length + 1))
  })
  let data: Record<MethodKey, number> | null = null
  if (input.randomNet) {
    const other = attribute(input.randomNet, input.x, input.baseline, input.background, input.kind, `${input.index}`)
    data = Object.fromEntries(
      METHOD_KEYS.map((k) => [k, explanationSimilarity(abs(original[k]), abs(other[k]))]),
    ) as Record<MethodKey, number>
  }
  return { cascade, data, layers: input.net.layers.length }
}
