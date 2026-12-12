/**
 * The masked-word fill-in of the note on encoder-only transformers, composed from omai-engine calls. Two one-block
 * transformers of the same size are trained with the same masked-language-modelling objective (`maskTokens`, BERT's
 * 80/10/10 rule at a 15% rate) on the words of omai-engine's nursery-rhyme corpus (16 rhymes, 526 words and
 * punctuation marks). They differ only in the attention mask: the encoder's self-attention is unmasked, so a hidden
 * word is predicted from the words on both sides; the other model's is causal, so it sees only the words on the left.
 */
import { maskTokens, xy } from 'omai-engine/data'
import { nurseryRhymes } from 'omai-engine/datasets'
import { crossEntropy } from 'omai-engine/losses'
import { blocks, type FitObjective, fit, type Module, type Params } from 'omai-engine/nn'
import { adamw, warmupCosineDecay } from 'omai-engine/optim'
import { keyFromPath, randint } from 'omai-engine/random'
import { softmax, tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'

/** Words per window, model width, heads, feed-forward width, rotary base and windows per minibatch. */
export const CONTEXT = 8
const WIDTH = 16
const HEADS = 2
const HIDDEN = 32
/** A small rotary base, so that the fastest rotations separate neighbouring words within a window of 8. */
const ROPE = 10
const BATCH = 32
/** Training windows (each with its own mask) and evaluation windows. */
const TRAIN_WINDOWS = 4096
const EVAL_WINDOWS = 256
/** Candidates kept per prediction. */
const TOP = 5

/** A paragraph break between rhymes, as a token. */
const BREAK = '¶'

/** The corpus as word ids. */
interface Corpus {
  readonly words: string[]
  readonly ids: number[]
  readonly index: Map<string, number>
}

let corpus: Corpus | undefined

/** Lower-cased words and punctuation marks of the rhymes, a break token between rhymes, and a sorted vocabulary. */
export function wordCorpus(): Corpus {
  if (corpus === undefined) {
    const tokens = (nurseryRhymes().documents ?? []).flatMap((doc) => [
      ...(doc.toLowerCase().match(/[a-z'-]+|[^\sa-z'-]/g) ?? []),
      BREAK,
    ])
    const words = [...new Set(tokens)].sort()
    const index = new Map(words.map((w, i) => [w, i]))
    corpus = { words, index, ids: tokens.map((w) => index.get(w) ?? 0) }
  }
  return corpus
}

/** Windows of the rhymes shown in the figure. */
export const LINES: readonly string[] = [
  'mary had a little lamb , its fleece',
  'the cow jumped over the moon ; the',
  'humpty dumpty sat on a wall , humpty',
  'jack and jill went up the hill to',
  'the little dog laughed to see such sport',
  'see how they run , see how they',
]

/** What a run is given. */
export interface WordFillInput {
  readonly steps: number
  readonly learningRate: number
  readonly seed: number
}

/** The most probable words at one position and their probabilities, best first. */
export interface Candidates {
  readonly words: string[]
  readonly probs: number[]
}

/** What a run returns. */
export interface WordFillResult {
  readonly input: WordFillInput
  /** The figure's lines as words. */
  readonly lines: string[][]
  /** `bidirectional[l][i]`: the encoder's candidates for word i of line l when that word alone is hidden. */
  readonly bidirectional: Candidates[][]
  /** `causal[l][i]`: the causal model's candidates for the same hidden word. */
  readonly causal: Candidates[][]
  /** Share of hidden words filled in correctly over the evaluation windows (every position equally often). */
  readonly accuracy: { readonly bidirectional: number; readonly causal: number }
  /** Training cross-entropy at the last step, nats per hidden word. */
  readonly loss: { readonly bidirectional: number; readonly causal: number }
  /** Words in the corpus and in its vocabulary. */
  readonly corpus: { readonly tokens: number; readonly vocabulary: number }
}

/** `count` windows of the corpus at seeded random offsets. */
function windows(count: number, seed: number, part: number): number[][] {
  const { ids } = wordCorpus()
  const starts = toFlat(randint(keyFromPath(seed, part), [count], 0, ids.length - CONTEXT))
  return starts.map((s) => ids.slice(s, s + CONTEXT))
}

/** The `TOP` most probable entries of a probability row, as words (the mask id is skipped). */
function top(row: readonly number[], words: readonly string[]): Candidates {
  const order = row
    .map((p, i) => [p, i] as const)
    .filter(([, i]) => i < words.length)
    .sort((a, b) => b[0] - a[0])
    .slice(0, TOP)
  return { words: order.map(([, i]) => words[i] ?? '?'), probs: order.map(([p]) => p) }
}

const argmax = (r: readonly number[]) => r.reduce((best, p, j) => (p > (r[best] ?? -1) ? j : best), 0)

/** Train one model with `fit` and AdamW on masked windows; returns its last minibatch loss. */
function train(
  model: blocks.TransformerLM,
  x: number[][],
  y: number[][],
  input: WordFillInput,
  part: number,
  progress: (fraction: number) => void,
): number {
  const steps = Math.max(1, Math.round(input.steps))
  const objective: FitObjective = (p, batch, scope) => {
    const logits = (scope.apply(p, batch.x) as unknown as blocks.StackOutput).output
    return crossEntropy(logits, batch.y as Value, { ignoreIndex: -1 })
  }
  let loss = Number.NaN
  // `fit` is typed for modules from tensors to tensors; the language model maps token ids to a `StackOutput`.
  fit(model as unknown as Module, xy(x, y), {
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
    epochs: Math.ceil((steps * BATCH) / x.length),
    batchSize: BATCH,
    clipNorm: 1,
    key: keyFromPath(input.seed, part, 1),
    callbacks: [
      {
        name: 'progress',
        onBatchEnd: (ctx) => {
          loss = ctx.loss
          if (ctx.step % 20 === 0) progress(ctx.step / steps)
          if (ctx.step >= steps) ctx.stop('enough steps')
        },
      },
    ],
  })
  return loss
}

/** Probabilities `[B, T, V]` of a model on a batch of id rows. */
function probabilities(model: blocks.TransformerLM, params: Params, rows: number[][]): number[][][] {
  return toArray(softmax(model.apply(params, tensor(rows)).output, -1)) as number[][][]
}

/** Each row with one position replaced by the mask id. */
const hide = (row: readonly number[], at: number, maskId: number) => row.map((c, j) => (j === at ? maskId : c))

/** Train both models and read their fill-in candidates and accuracy. */
export function wordFill(input: WordFillInput, progress: (fraction: number) => void = () => {}): WordFillResult {
  const { words, index, ids } = wordCorpus()
  const vocabulary = words.length
  const maskId = vocabulary
  const make = (causal: boolean, part: number) =>
    new blocks.TransformerLM(vocabulary + 1, WIDTH, 1, HEADS, {
      gated: false,
      hidden: HIDDEN,
      rope: ROPE,
      causal,
      key: keyFromPath(input.seed, part),
    })
  const models = { bidirectional: make(false, 1), causal: make(true, 2) }

  const data = windows(TRAIN_WINDOWS, input.seed, 3)
  const masked = maskTokens(data, { rate: 0.15, maskId, vocabulary }, keyFromPath(input.seed, 4))
  const x = toArray(masked.input) as number[][]
  const y = toArray(masked.targets) as number[][]
  const loss = {
    bidirectional: train(models.bidirectional, x, y, input, 5, (f) => progress(0.5 * f)),
    causal: train(models.causal, x, y, input, 6, (f) => progress(0.5 + 0.5 * f)),
  }

  // Evaluation: window k hides position k mod CONTEXT.
  const held = windows(EVAL_WINDOWS, input.seed, 7)
  const rows = held.map((row, k) => hide(row, k % CONTEXT, maskId))
  const accuracyOf = (model: blocks.TransformerLM) => {
    // `fit` loaded the trained parameters back into the model.
    const p = probabilities(model, model.params, rows)
    return held.filter((row, k) => argmax(p[k]?.[k % CONTEXT] ?? []) === row[k % CONTEXT]).length / EVAL_WINDOWS
  }

  const lines = LINES.map((line) => line.split(' '))
  const candidatesOf = (model: blocks.TransformerLM) =>
    lines.map((line) => {
      const lineIds = line.map((w) => index.get(w) ?? 0)
      const p = probabilities(
        model,
        model.params,
        lineIds.map((_, i) => hide(lineIds, i, maskId)),
      )
      return lineIds.map((_, i) => top(p[i]?.[i] ?? [], words))
    })
  progress(1)
  return {
    input,
    lines,
    bidirectional: candidatesOf(models.bidirectional),
    causal: candidatesOf(models.causal),
    accuracy: { bidirectional: accuracyOf(models.bidirectional), causal: accuracyOf(models.causal) },
    loss,
    corpus: { tokens: ids.length, vocabulary },
  }
}
