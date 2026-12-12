/**
 * A three-block transformer trained on Fibonacci sequences modulo 5, and the logit and tuned lenses read off it, for the
 * figure of logit-lens. Every next token from the third on is the sum of the two before it modulo 5, so the model has to
 * fetch the previous token with attention and add it to the current one; nothing in the current token alone predicts
 * the next. The model is omai-engine's `TransformerLM` trained with `fit` (Adam); the lenses are the engine's
 * `logitLens`, `tunedLensAlgorithm` and `lensDivergence`.
 */
import { xy } from 'omai-engine/data'
import { lensDivergence, logitLens, residualModel, type TunedLens, tunedLensAlgorithm } from 'omai-engine/explain'
import { crossEntropy } from 'omai-engine/losses'
import { blocks, type FitObjective, fit, type Module } from 'omai-engine/nn'
import { adam } from 'omai-engine/optim'
import { keyFromPath, randint } from 'omai-engine/random'
import { tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'
import { runAlgorithm } from 'omai-engine/trace'

/** Tokens are the residues 0 to 4. */
export const MODULUS = 5
/** Tokens per sequence. */
export const LENGTH = 12
/** Transformer blocks; the lenses read the stream at `LAYERS + 1` depths. */
export const LAYERS = 3
/** Held-out sequences offered as prompts. */
export const PROMPTS = 8
const WIDTH = 16
const ROWS = 256
const HELD_OUT = 64
const BATCH = 16
const LENS_ROWS = 64
const LENS_STEPS = 100

/** The input of {@link lensStudy}. */
export interface LensInput {
  readonly steps: number
  readonly learningRate: number
  readonly seed: number
}

/** One lens read on one prompt: `[depth][position]`, depth 0 the embeddings and the last depth the model's output. */
export interface LensReading {
  /** Probability the lens gives the true next token. */
  readonly probability: number[][]
  /** The lens's top token. */
  readonly prediction: number[][]
}

/** A held-out prompt read with both lenses. */
export interface LensPrompt {
  readonly tokens: number[]
  readonly logit: LensReading
  readonly tuned: LensReading
}

/** The trained model and what the lenses read off it. */
export interface LensStudy {
  readonly input: LensInput
  /** Mean held-out cross-entropy (nats), and its floor: the first next token is a uniform guess, ln 5 over 11 positions. */
  readonly loss: number
  readonly floor: number
  /** Training loss every 10 steps. */
  readonly curve: { step: number; loss: number }[]
  /** Mean KL divergence (nats) from the model's output to each depth's lens, over held-out sequences. */
  readonly divergence: { readonly logit: number[]; readonly tuned: number[] }
  readonly prompts: LensPrompt[]
}

/** Sequences of the task: two seeded random residues, then each token the sum of the two before it modulo 5. */
export function fibonacciRows(seed: number, stream: number, rows: number): number[][] {
  const starts = toArray(randint(keyFromPath(seed, stream), [rows, 2], 0, MODULUS)) as number[][]
  return starts.map(([a = 0, b = 0]) => {
    const r = [a, b]
    while (r.length < LENGTH) r.push(((r.at(-1) ?? 0) + (r.at(-2) ?? 0)) % MODULUS)
    return r
  })
}

/** The first {@link PROMPTS} held-out sequences with distinct starts, leaving out the constant sequence of zeros. */
function distinctPrompts(rows: number[][]): number[][] {
  const seen = new Set<string>()
  const out: number[][] = []
  for (const r of rows) {
    const start = `${r[0]},${r[1]}`
    if (start === '0,0' || seen.has(start)) continue
    seen.add(start)
    out.push(r)
    if (out.length === PROMPTS) break
  }
  return out
}

/** Next-token targets, with the last position ignored. */
const targetsOf = (rows: number[][]): number[][] =>
  rows.map((r) => r.map((_, i) => (i < LENGTH - 1 ? (r[i + 1] ?? 0) : -1)))

/** Train the model and its tuned lens, then read both lenses (about 1.5 s at 200 steps). */
export function lensStudy(input: LensInput, progress: (fraction: number) => void = () => {}): LensStudy {
  const train = fibonacciRows(input.seed, 0, ROWS)
  const test = fibonacciRows(input.seed, 1, HELD_OUT)
  const lm = new blocks.TransformerLM(MODULUS, WIDTH, LAYERS, 2, {
    gated: false,
    hidden: 4,
    tieEmbeddings: false,
    key: keyFromPath(input.seed, 2),
  })
  const objective: FitObjective = (p, batch, scope) =>
    crossEntropy((scope.apply(p, batch.x) as unknown as blocks.StackOutput).output, batch.y as Value, {
      ignoreIndex: -1,
    })
  const steps = Math.max(1, Math.round(input.steps))
  const curve: { step: number; loss: number }[] = []
  // `fit` is typed for modules from tensors to tensors; the language model maps token ids to a `StackOutput`.
  fit(lm as unknown as Module, xy(train, targetsOf(train)), {
    objective,
    optimizer: adam({ learningRate: input.learningRate }),
    epochs: Math.max(1, Math.ceil((steps * BATCH) / ROWS)),
    batchSize: BATCH,
    clipNorm: 1,
    key: keyFromPath(input.seed, 3),
    callbacks: [
      {
        name: 'curve',
        onBatchEnd: (ctx) => {
          if (ctx.step % 10 === 0 && ctx.step <= steps) {
            curve.push({ step: ctx.step, loss: ctx.loss })
            progress((0.8 * ctx.step) / steps)
          }
          if (ctx.step >= steps) ctx.stop('enough steps')
        },
      },
    ],
  })
  const model = residualModel(lm)
  const loss =
    toFlat(crossEntropy(model.run(test).logits, tensor(targetsOf(test)), { ignoreIndex: -1 }))[0] ?? Number.NaN
  const lens: TunedLens = runAlgorithm(
    tunedLensAlgorithm(model, train.slice(0, LENS_ROWS), { steps: LENS_STEPS, learningRate: 0.05 }),
    {
      maxSteps: LENS_STEPS,
    },
  ).state.lens
  progress(0.95)
  const read = (tokens: number[], translators?: TunedLens): LensReading => {
    // The last position has no next token in the prompt; rank the model's own answer there.
    const targets = tokens.map((t, i) => tokens[i + 1] ?? t)
    const r = logitLens(model, tokens, translators === undefined ? { targets } : { targets, translators })
    return {
      probability: toArray(r.targetProbability ?? r.entropy) as number[][],
      prediction: toArray(r.prediction) as number[][],
    }
  }
  return {
    input,
    loss,
    floor: Math.log(MODULUS) / (LENGTH - 1),
    curve,
    divergence: { logit: lensDivergence(model, test), tuned: lensDivergence(model, test, lens) },
    prompts: distinctPrompts(test).map((tokens) => ({ tokens, logit: read(tokens), tuned: read(tokens, lens) })),
  }
}
