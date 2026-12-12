/**
 * The information-bottleneck figure: a joint distribution of an input X with twelve equally likely values on a line and a
 * label Y with three values whose conditional p(y | x) changes smoothly along the line, and the engine's bottleneck
 * (`bottleneckCurveAlgorithm`, Tishby's self-consistent iteration run to convergence at each beta, each solution started
 * from the last) swept over a grid of beta, keeping the encoder q(z | x) and the two informations at every beta. The
 * critical beta, where the first cluster splits off, is the engine's `bottleneckCriticalBeta`.
 */
import { bottleneckCriticalBeta, bottleneckCurveAlgorithm, mutualInformation } from 'omai-engine/information'
import { item } from 'omai-engine/tensor'
import { type RunResult, runAlgorithm } from 'omai-engine/trace'

/** The number of values of X. */
export const INPUTS = 12
/** The number of values of Y. */
export const LABELS = 3
/** Where along the line each label is most likely. */
const CENTRES = [1.5, 5.5, 9.5]

/** The beta grid: 61 values spaced evenly in log beta from 1 to 100. */
export const BETAS = Array.from({ length: 61 }, (_, i) => 10 ** (i / 30))

/** p(y | x) for each x: a softmax over labels of -(x - c_y)^2 / (2 width^2); a wider width overlaps the labels more. */
export function labelConditional(width: number): number[][] {
  return Array.from({ length: INPUTS }, (_, x) => {
    const logits = CENTRES.map((c) => -((x - c) ** 2) / (2 * width * width))
    const top = Math.max(...logits)
    const w = logits.map((l) => Math.exp(l - top))
    const s = w.reduce((a, b) => a + b, 0)
    return w.map((v) => v / s)
  })
}

/** The joint p(x, y) = p(y | x) / INPUTS, as a [INPUTS, LABELS] table. */
export function jointOf(conditional: readonly (readonly number[])[]): number[][] {
  return conditional.map((row) => row.map((p) => p / INPUTS))
}

export interface SweepInput {
  /** The width of the label conditional along the line (larger: noisier labels). */
  readonly width: number
  /** The number of values the code Z may take. */
  readonly clusters: number
  readonly seed: number
}

export interface Sweep {
  readonly betas: readonly number[]
  /** I(X; Z) in bits at each beta. */
  readonly compression: number[]
  /** I(Z; Y) in bits at each beta. */
  readonly relevance: number[]
  /** The encoder q(z | x) at each beta, [beta][x][z]. */
  readonly encoders: number[][][]
  /** The beta at which the trivial code stops being optimal. */
  readonly criticalBeta: number
  /** I(X; Y) in bits: the most relevance any code can keep. */
  readonly information: number
  readonly conditional: number[][]
}

/**
 * The encoder with interchangeable code values merged: values whose decoders p(y | z) differ by less than `tolerance` in
 * total variation predict Y identically, so their columns are summed. Values that no input uses are dropped, and the rest
 * are ordered by the mean position of the inputs they hold. Returns rows by code value, columns by input.
 */
export function distinctCodes(
  encoder: readonly (readonly number[])[],
  conditional: readonly (readonly number[])[],
  tolerance = 1e-3,
): number[][] {
  const codes = encoder[0]?.length ?? 0
  const columns = Array.from({ length: codes }, (_, z) => encoder.map((row) => row[z] ?? 0))
  const used = columns.filter((c) => c.reduce((a, b) => a + b, 0) > 1e-6 * encoder.length)
  const decoder = (c: readonly number[]): number[] => {
    const mass = c.reduce((a, b) => a + b, 0)
    return Array.from({ length: LABELS }, (_, y) => c.reduce((s, q, x) => s + q * (conditional[x]?.[y] ?? 0), 0) / mass)
  }
  const groups: { column: number[]; decoder: number[] }[] = []
  for (const c of used) {
    const d = decoder(c)
    const same = groups.find((g) => 0.5 * g.decoder.reduce((s, v, y) => s + Math.abs(v - (d[y] ?? 0)), 0) < tolerance)
    if (same === undefined) groups.push({ column: [...c], decoder: d })
    else c.forEach((q, x) => (same.column[x] = (same.column[x] ?? 0) + q))
  }
  const centre = (c: readonly number[]): number =>
    c.reduce((s, q, x) => s + q * x, 0) /
    Math.max(
      c.reduce((a, b) => a + b, 0),
      1e-12,
    )
  return groups.map((g) => g.column).sort((a, b) => centre(a) - centre(b))
}

/** Sweep the bottleneck up the beta grid, one engine step per beta, keeping each encoder. */
export function bottleneckSweep(input: SweepInput): Sweep {
  const conditional = labelConditional(input.width)
  const joint = jointOf(conditional)
  const algorithm = bottleneckCurveAlgorithm(joint, BETAS, { clusters: input.clusters, iterations: 3000 })
  const compression: number[] = []
  const relevance: number[] = []
  const encoders: number[][][] = []
  let run: RunResult<ReturnType<typeof algorithm.init>> | undefined
  for (let t = 0; t < BETAS.length; t++) {
    run = runAlgorithm(algorithm, {
      seed: input.seed,
      maxSteps: 1,
      ...(run === undefined ? {} : { start: { state: run.state, step: t } }),
    })
    const s = run.state
    compression.push(s.points[2 * t] ?? 0)
    relevance.push(s.points[2 * t + 1] ?? 0)
    encoders.push(
      Array.from({ length: INPUTS }, (_, x) =>
        Array.from({ length: input.clusters }, (_, z) => s.encoder[x * input.clusters + z] ?? 0),
      ),
    )
  }
  return {
    betas: BETAS,
    compression,
    relevance,
    encoders,
    criticalBeta: bottleneckCriticalBeta(joint),
    information: item(mutualInformation(joint, { base: 2 })),
    conditional,
  }
}
