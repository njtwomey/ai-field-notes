/**
 * The parity study of the note on what transformers can compute, composed from omai-engine calls. Two small causal
 * transformers learn the parity of $n$ random bits. The direct model reads the bits and a query token and must give
 * the parity at once. The scratchpad model writes the running parity after every bit, so each written token is the
 * exclusive or of the bit just read and the token before it, and the last one is the answer. Both are trained with
 * `fit` and AdamW for the same number of steps and read on fresh strings, the scratchpad model decoding its own
 * tokens greedily.
 */
import { xy } from 'omai-engine/data'
import { crossEntropy } from 'omai-engine/losses'
import { blocks, type FitObjective, fit, type Module } from 'omai-engine/nn'
import { adamw, warmupCosineDecay } from 'omai-engine/optim'
import { keyFromPath, randint } from 'omai-engine/random'
import { tensor, toArray, type Value } from 'omai-engine/tensor'

/** Token ids: the bits 0 and 1, the running parities 0 and 1 written by the model, and the query token. */
const BIT = [0, 1]
const RUN = [2, 3]
const QUERY = 4
const VOCABULARY = 5
const WIDTH = 16
const LAYERS = 1
const HEADS = 2
const BATCH = 32
const TRAIN_STRINGS = 4096
const EVAL_STRINGS = 128
/** Readings of the held-out accuracy per run. */
const READINGS = 10

/** What a study is given. */
export interface ParityInput {
  readonly bits: number
  readonly steps: number
  readonly learningRate: number
  readonly seed: number
}

/** Held-out accuracy of one model during training. */
export interface ParityCurve {
  readonly steps: number[]
  /** Share of fresh strings whose final answer is the parity. */
  readonly accuracy: number[]
}

/** What a study returns. */
export interface ParityResult {
  readonly input: ParityInput
  readonly direct: ParityCurve
  readonly scratchpad: ParityCurve
  /** One fresh string, the direct model's answer, and the scratchpad the model wrote for it. */
  readonly example: { readonly bits: number[]; readonly direct: number; readonly written: number[] }
}

const parityOf = (bits: readonly number[]) => bits.reduce((a, b) => a ^ b, 0)

/** `count` strings of `n` random bits. */
function strings(count: number, n: number, seed: number, part: number): number[][] {
  return toArray(randint(keyFromPath(seed, part), [count, n], 0, 2)) as number[][]
}

/** Direct rows: the bits and the query token, with the parity as the only target (at the query). */
function directRows(bits: number[][]): { x: number[][]; y: number[][] } {
  return {
    x: bits.map((b) => [...b.map((v) => BIT[v] ?? 0), QUERY]),
    y: bits.map((b) => [...b.map(() => -1), RUN[parityOf(b)] ?? 2]),
  }
}

/**
 * Scratchpad rows: bit, running parity, bit, running parity, ... Each bit position's target is the running parity
 * after it; the next bit cannot be predicted, so the running-parity positions have no target.
 */
function scratchRows(bits: number[][]): { x: number[][]; y: number[][] } {
  const x: number[][] = []
  const y: number[][] = []
  for (const b of bits) {
    const row: number[] = []
    const target: number[] = []
    let s = 0
    for (const v of b) {
      s ^= v
      row.push(BIT[v] ?? 0, RUN[s] ?? 2)
      target.push(RUN[s] ?? 2, -1)
    }
    x.push(row)
    y.push(target)
  }
  return { x, y }
}

/** Index of the largest of the two running-parity logits, as a bit. */
const answer = (logits: readonly number[]) => ((logits[RUN[1] ?? 3] ?? 0) > (logits[RUN[0] ?? 2] ?? 0) ? 1 : 0)

/** The direct model's answers. */
function directAnswers(model: blocks.TransformerLM, bits: number[][]): number[] {
  const logits = toArray(model.apply(model.params, tensor(directRows(bits).x)).output) as number[][][]
  return logits.map((row) => answer(row[row.length - 1] ?? []))
}

/** The scratchpad model's written tokens, decoded greedily: after each bit it writes its own running parity. */
function scratchAnswers(model: blocks.TransformerLM, bits: number[][]): number[][] {
  const rows: number[][] = bits.map(() => [])
  const written: number[][] = bits.map(() => [])
  const n = bits[0]?.length ?? 0
  for (let i = 0; i < n; i++) {
    rows.forEach((row, k) => row.push(BIT[bits[k]?.[i] ?? 0] ?? 0))
    const logits = toArray(model.apply(model.params, tensor(rows)).output) as number[][][]
    rows.forEach((row, k) => {
      const s = answer(logits[k]?.[row.length - 1] ?? [])
      written[k]?.push(s)
      row.push(RUN[s] ?? 2)
    })
  }
  return written
}

/** Train one model and read its held-out accuracy `READINGS` times. */
function train(
  model: blocks.TransformerLM,
  rows: { x: number[][]; y: number[][] },
  input: ParityInput,
  part: number,
  score: () => number,
  progress: (fraction: number) => void,
): ParityCurve {
  const steps = Math.max(1, Math.round(input.steps))
  const every = Math.max(1, Math.round(steps / READINGS))
  const objective: FitObjective = (p, batch, scope) => {
    const logits = (scope.apply(p, batch.x) as unknown as blocks.StackOutput).output
    return crossEntropy(logits, batch.y as Value, { ignoreIndex: -1 })
  }
  const curve: ParityCurve = { steps: [0], accuracy: [score()] }
  // `fit` is typed for modules from tensors to tensors; the language model maps token ids to a `StackOutput`.
  fit(model as unknown as Module, xy(rows.x, rows.y), {
    objective,
    optimizer: adamw({
      learningRate: warmupCosineDecay({
        start: 0,
        peak: input.learningRate,
        end: 0.1 * input.learningRate,
        warmupSteps: Math.round(0.1 * steps),
        totalSteps: steps,
      }),
      b1: 0.9,
      b2: 0.98,
      weightDecay: 0.01,
    }),
    epochs: Math.ceil((steps * BATCH) / rows.x.length),
    batchSize: BATCH,
    clipNorm: 1,
    key: keyFromPath(input.seed, part, 1),
    callbacks: [
      {
        name: 'readings',
        onBatchEnd: (ctx) => {
          if (ctx.step % every === 0 || ctx.step >= steps) {
            // The model's own parameters are read by `score`, so load the current ones first.
            model.setParams(ctx.params)
            curve.steps.push(ctx.step)
            curve.accuracy.push(score())
            progress(ctx.step / steps)
          }
          if (ctx.step >= steps) ctx.stop('enough steps')
        },
      },
    ],
  })
  return curve
}

/** Train the direct and the scratchpad model on strings of `input.bits` bits. */
export function parityStudy(input: ParityInput, progress: (fraction: number) => void = () => {}): ParityResult {
  const n = Math.max(1, Math.round(input.bits))
  const make = (part: number) =>
    new blocks.TransformerLM(VOCABULARY, WIDTH, LAYERS, HEADS, {
      gated: false,
      hidden: 2 * WIDTH,
      key: keyFromPath(input.seed, part),
    })
  const trainBits = strings(TRAIN_STRINGS, n, input.seed, 1)
  const heldBits = strings(EVAL_STRINGS, n, input.seed, 2)
  const truth = heldBits.map(parityOf)
  const share = (answers: number[]) => answers.filter((a, k) => a === truth[k]).length / EVAL_STRINGS

  const directModel = make(3)
  const direct = train(
    directModel,
    directRows(trainBits),
    input,
    4,
    () => share(directAnswers(directModel, heldBits)),
    (f) => progress(0.5 * f),
  )
  const scratchModel = make(5)
  const scratchpad = train(
    scratchModel,
    scratchRows(trainBits),
    input,
    6,
    () => share(scratchAnswers(scratchModel, heldBits).map((w) => w[w.length - 1] ?? 0)),
    (f) => progress(0.5 + 0.5 * f),
  )
  const first = heldBits.slice(0, 1)
  progress(1)
  return {
    input,
    direct,
    scratchpad,
    example: {
      bits: first[0] ?? [],
      direct: directAnswers(directModel, first)[0] ?? 0,
      written: scratchAnswers(scratchModel, first)[0] ?? [],
    },
  }
}
