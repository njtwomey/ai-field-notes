/**
 * Time-contrastive learning (Hyvärinen and Morioka, 2016) on a toy nonlinear ICA problem, for the figure of the
 * nonlinear-independent-component-analysis note. Composed from engine calls; it stands in for a missing engine
 * `timeContrastiveLearning` (see OMAI_ENGINE_GAPS.md, Parts V/VI build-out).
 *
 * Two independent Laplace sources change their scales from one time segment to the next. An invertible network mixes
 * them: rotations by random angles with a leaky ReLU between consecutive rotations, so one layer is a linear mixture. TCL trains a feature network (`mlp` with an
 * absolute-value output layer, as in the paper for Laplace sources) and a multinomial logistic regression on top of it
 * to tell which segment each observation came from (`fit` with `crossEntropy`). By the TCL theorem the features equal
 * the absolute sources up to an invertible linear map, which `fastIca` then removes. The baseline is `fastIca` on the
 * observations, linear ICA applied to a nonlinear mixture.
 */
import { xyClasses } from 'omai-engine/data'
import { fastIca } from 'omai-engine/decomposition'
import { crossEntropy } from 'omai-engine/losses'
import { fit, functional, Lambda, LeakyReLU, Linear, leakyRelu, mlp, Sequential } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { foldIn, keyFromPath, laplace, uniform } from 'omai-engine/random'
import { corrcoef } from 'omai-engine/stats'
import { abs, matmul, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'

/** The number of sources and of observed signals. */
export const SOURCES = 2
const HIDDEN = 32
/** The slope of the mixing network's leaky ReLU for negative inputs. */
const SLOPE = 0.2
const BATCH = 128

/** The input of {@link tclRun}. */
export interface TclInput {
  /** Layers of the mixing network: 1 is a linear mixture, each further layer adds one leaky ReLU. */
  readonly layers: number
  /** The number of time segments, each with its own source scales. */
  readonly segments: number
  /** Observations per segment. */
  readonly perSegment: number
  /** Shuffle the segment labels, so they carry no information about the sources. */
  readonly shuffled: boolean
  readonly epochs: number
  readonly learningRate: number
  readonly seed: number
}

/** A finished run: the data, the recoveries and their correlations with the true sources. */
export interface TclResult {
  readonly input: TclInput
  /** The sources `[n][2]` and the observations `[n][2]`. */
  readonly sources: number[][]
  readonly observed: number[][]
  readonly segment: number[]
  /** The recovered components after TCL and linear ICA, `[n][2]`, matched to the sources in order and sign. */
  readonly tcl: number[][]
  /** The components of linear ICA on the observations, matched the same way. */
  readonly linear: number[][]
  /** |correlation| of each matched component with the absolute source |s_i|, for TCL and for linear ICA. */
  readonly tclCorrelation: number[]
  readonly linearCorrelation: number[]
  /** Segment-classification accuracy of the trained network and the chance level 1 / segments. */
  readonly accuracy: number
  readonly losses: number[]
}

/** The sources, segment labels and nonlinear mixtures of one seed. */
export function nonstationaryMixture(seed: number, segments: number, perSegment: number, layers: number) {
  const root = keyFromPath(seed, 11)
  const n = segments * perSegment
  const sources: number[][] = Array.from({ length: n }, () => [0, 0])
  const segment: number[] = []
  // Each source's scale in each segment is e^u with u uniform on [-1.2, 1.2], so scales run from 0.3 to 3.3.
  const logScale = toArray(uniform(foldIn(root, 0), [segments, SOURCES], { low: -1.2, high: 1.2 })) as number[][]
  for (let t = 0; t < segments; t++) {
    for (let i = 0; i < SOURCES; i++) {
      const draw = toFlat(laplace(foldIn(foldIn(root, 1), t * SOURCES + i), [perSegment], 0, Math.exp(logScale[t][i])))
      for (let k = 0; k < perSegment; k++) sources[t * perSegment + k][i] = draw[k]
    }
    for (let k = 0; k < perSegment; k++) segment.push(t)
  }
  // The mixing network: rotations by random angles with a leaky ReLU between them, so it is invertible and no layer
  // squashes a direction.
  const angles = toFlat(uniform(foldIn(root, 2), [layers], { low: 0.3, high: Math.PI - 0.3 }))
  let h: Value = tensor(sources)
  angles.forEach((a, l) => {
    const rotation = tensor([
      [Math.cos(a), Math.sin(a)],
      [-Math.sin(a), Math.cos(a)],
    ])
    h = matmul(h, rotation)
    if (l + 1 < angles.length) h = leakyRelu(h, SLOPE)
  })
  const mixed = toArray(h) as number[][]
  // Standardise each observed signal.
  const observed = standardise(mixed)
  return { sources, segment, observed, logScale }
}

function standardise(rows: number[][]): number[][] {
  const d = rows[0].length
  const mean = Array.from({ length: d }, (_, j) => rows.reduce((s, r) => s + r[j], 0) / rows.length)
  const sd = Array.from(
    { length: d },
    (_, j) => Math.sqrt(rows.reduce((s, r) => s + (r[j] - mean[j]) ** 2, 0) / rows.length) || 1,
  )
  return rows.map((r) => r.map((v, j) => (v - mean[j]) / sd[j]))
}

/** Linear ICA of the rows by the engine's FastICA. */
function ica(rows: number[][], seed: number): number[][] {
  const fitted = fastIca.with({ nComponents: SOURCES }).fit({ x: rows }, { key: keyFromPath(seed, 13), explain: false })
  return toArray(fitted.transform(rows)) as number[][]
}

/**
 * Match each estimated component to a source by the largest |correlation| between the component's absolute value and
 * the source's absolute value (two sources: try both pairings), and flip its sign to agree with the source.
 */
function matchToSources(estimate: number[][], sources: number[][], useAbs: boolean) {
  const col = (rows: number[][], j: number) => rows.map((r) => r[j])
  const target = (j: number) => col(sources, j).map(Math.abs)
  const feature = (j: number) => (useAbs ? col(estimate, j).map(Math.abs) : col(estimate, j))
  const r = (a: number[], b: number[]) => (toArray(corrcoef(a, b)) as number[][])[0][1]
  const c = [0, 1].map((e) => [0, 1].map((s) => Math.abs(r(feature(e), target(s)))))
  const straight = c[0][0] + c[1][1]
  const crossed = c[0][1] + c[1][0]
  const order = straight >= crossed ? [0, 1] : [1, 0]
  const matched = estimate.map((row) => order.map((e) => row[e]))
  const signs = [0, 1].map((s) => Math.sign(r(col(matched, s), col(sources, s))) || 1)
  return {
    rows: matched.map((row) => row.map((v, s) => v * signs[s])),
    correlation: [0, 1].map((s) => c[order[s]][s]),
  }
}

/** Run TCL and the linear baseline for one setting (about a second at the defaults). */
export function tclRun(input: TclInput, progress: (fraction: number) => void = () => {}): TclResult {
  const { sources, segment, observed } = nonstationaryMixture(
    input.seed,
    input.segments,
    input.perSegment,
    input.layers,
  )
  const root = keyFromPath(input.seed, 12)
  const labels = input.shuffled
    ? toFlat(uniform(foldIn(root, 0), [segment.length])).map((u) => Math.floor(u * input.segments))
    : segment
  const leaky = () => new LeakyReLU(0.2)
  const features = new Sequential(
    mlp([SOURCES, HIDDEN, HIDDEN, SOURCES], { activation: leaky }),
    new Lambda((h) => abs(h)),
  )
  const model = new Sequential(features, new Linear(SOURCES, input.segments))
  model.setParams(functional(model).init(foldIn(root, 1)))
  const perEpoch = Math.ceil(segment.length / BATCH)
  let step = 0
  const run = fit(model, xyClasses(observed, labels), {
    loss: crossEntropy,
    optimizer: adam({ learningRate: input.learningRate }),
    epochs: input.epochs,
    batchSize: BATCH,
    key: foldIn(root, 2),
    callbacks: [
      {
        name: 'progress',
        onBatchEnd: () => {
          step++
          if (step % 20 === 0) progress(step / (input.epochs * perEpoch))
        },
      },
    ],
  })
  const logits = toArray(model.forward(observed)) as number[][]
  let right = 0
  logits.forEach((row, i) => {
    if (row.indexOf(Math.max(...row)) === labels[i]) right++
  })
  const h = toArray(features.forward(observed)) as number[][]
  const tcl = matchToSources(ica(h, input.seed), sources, false)
  const linear = matchToSources(ica(observed, input.seed), sources, true)
  return {
    input,
    sources,
    observed,
    segment,
    tcl: tcl.rows,
    linear: linear.rows,
    tclCorrelation: tcl.correlation,
    linearCorrelation: linear.correlation,
    accuracy: right / labels.length,
    losses: [...run.losses],
  }
}
