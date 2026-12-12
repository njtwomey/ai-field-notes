/**
 * Closed-form parameter, FLOP, KV-cache and decoding-time counts of a decoder-only transformer, for the figures of the
 * note on parameters and FLOPs of a transformer. It stands in for a missing omai-engine function (`transformerCost`, see
 * OMAI_ENGINE_GAPS.md): omai-engine's `layerCost` counts each dense projection, and this module adds the attention
 * scores, the KV cache and the time of one decoding step on an accelerator with a given peak rate and memory bandwidth.
 *
 * Conventions: one multiply-add is two FLOPs; biases, positional tables and element-wise operations (normalisation,
 * activations, softmax) are left out of the FLOPs; normalisation layers are RMSNorm gains (one parameter per channel).
 */
import { layerCost } from 'omai-engine/nn'

/** The sizes that fix a decoder-only transformer's cost. */
export interface TransformerShape {
  /** Width of the residual stream, $d$. */
  readonly width: number
  /** Blocks, $L$. */
  readonly layers: number
  /** Query heads, $h$; each has width $d_h = d / h$. */
  readonly heads: number
  /** Key-value heads, $g$ (grouped-query attention when $g < h$). */
  readonly kvHeads: number
  /** Hidden width of the feed-forward layer, $f$. */
  readonly ffnWidth: number
  /** A gated (SwiGLU) feed-forward layer with three matrices, or a plain one with two. */
  readonly gated: boolean
  /** Vocabulary size, $V$. */
  readonly vocabulary: number
  /** One shared embedding and output matrix, or two. */
  readonly tied: boolean
}

/** Parameters by component, over the whole model. */
export interface ParameterCounts {
  readonly embedding: number
  readonly attention: number
  readonly feedForward: number
  readonly norms: number
  /** The output head (0 when tied to the embedding). */
  readonly head: number
  readonly total: number
  /** The block parameters, without the embedding and the head: Kaplan et al.'s $N$. */
  readonly nonEmbedding: number
}

/** Forward FLOPs for one token, by component. */
export interface TokenFlops {
  /** The query, key, value and output projections. */
  readonly projections: number
  /** Query-key scores and the weighted sum of values. */
  readonly scores: number
  readonly feedForward: number
  /** The output head. */
  readonly head: number
  readonly total: number
}

const dense = (fanIn: number, fanOut: number) => layerCost({ kind: 'dense', outFeatures: fanOut, bias: false }, [fanIn])

/** Width of one head, $d_h = d / h$. */
export const headWidth = (s: TransformerShape) => s.width / s.heads

/** The parameter counts of a model. */
export function parameterCounts(s: TransformerShape): ParameterCounts {
  const dh = headWidth(s)
  const q = dense(s.width, s.heads * dh).params
  const kv = dense(s.width, s.kvHeads * dh).params
  const o = dense(s.heads * dh, s.width).params
  const attention = s.layers * (q + 2 * kv + o)
  const up = dense(s.width, s.ffnWidth).params
  const down = dense(s.ffnWidth, s.width).params
  const feedForward = s.layers * ((s.gated ? 2 : 1) * up + down)
  const norms = (2 * s.layers + 1) * s.width
  const embedding = s.vocabulary * s.width
  const head = s.tied ? 0 : dense(s.width, s.vocabulary).params
  const nonEmbedding = attention + feedForward + norms
  return { embedding, attention, feedForward, norms, head, nonEmbedding, total: nonEmbedding + embedding + head }
}

/**
 * Forward FLOPs of one token that attends to `keys` earlier tokens (itself included): two FLOPs per multiply-add of
 * every projection, and $2 d_h$ FLOPs per key and head for the score and again for the weighted value, $4 \cdot keys
 * \cdot d$ per block.
 */
export function forwardFlops(s: TransformerShape, keys: number): TokenFlops {
  const dh = headWidth(s)
  const mac = (fanIn: number, fanOut: number) => dense(fanIn, fanOut).multiplyAdds
  const projections =
    2 * s.layers * (mac(s.width, s.heads * dh) + 2 * mac(s.width, s.kvHeads * dh) + mac(s.heads * dh, s.width))
  const feedForward = 2 * s.layers * ((s.gated ? 2 : 1) * mac(s.width, s.ffnWidth) + mac(s.ffnWidth, s.width))
  const scores = 2 * s.layers * 2 * keys * s.heads * dh
  const head = 2 * mac(s.width, s.vocabulary)
  return { projections, scores, feedForward, head, total: projections + scores + feedForward + head }
}

const scale = (f: TokenFlops, k: number): TokenFlops => ({
  projections: k * f.projections,
  scores: k * f.scores,
  feedForward: k * f.feedForward,
  head: k * f.head,
  total: k * f.total,
})

/**
 * FLOPs per token of training on sequences of `n` tokens: the forward pass at the mean number of keys under a causal
 * mask, $(n + 1) / 2$, and a backward pass of twice its cost.
 */
export const trainingFlops = (s: TransformerShape, n: number) => scale(forwardFlops(s, (n + 1) / 2), 3)

/** FLOPs per token of prefilling a prompt of `n` tokens: one forward pass at the mean number of keys. */
export const prefillFlops = (s: TransformerShape, n: number) => forwardFlops(s, (n + 1) / 2)

/** FLOPs of decoding one token after `n` cached tokens. */
export const decodeFlops = (s: TransformerShape, n: number) => forwardFlops(s, n + 1)

/** Bytes of keys and values cached per token, $2 L g d_h b$. */
export const kvBytesPerToken = (s: TransformerShape, bytesPerValue = 2) =>
  2 * s.layers * s.kvHeads * headWidth(s) * bytesPerValue

/** An accelerator: peak dense FLOP/s at the working precision, and memory bandwidth in bytes per second. */
export interface Accelerator {
  readonly peakFlops: number
  readonly bandwidth: number
}

/** NVIDIA H100 SXM: 989 TFLOP/s dense in bf16, 3.35 TB/s of HBM3 bandwidth. */
export const H100: Accelerator = { peakFlops: 989e12, bandwidth: 3.35e12 }

/** One decoding step of a batch of sequences, each with `context` cached tokens. */
export interface DecodeStep {
  /** FLOPs of the step (all sequences). */
  readonly flops: number
  /** Bytes read: every weight once, and every sequence's cache. */
  readonly bytes: number
  /** FLOPs per byte read. */
  readonly intensity: number
  /** Seconds at peak arithmetic and at full bandwidth. */
  readonly computeTime: number
  readonly memoryTime: number
  /** The longer of the two: the step is bound by whichever resource it would exhaust first. */
  readonly stepTime: number
  readonly bound: 'memory' | 'compute'
  /** Tokens generated per second over the batch. */
  readonly tokensPerSecond: number
}

/**
 * The roofline time of one decoding step: `batch` sequences each read the weights once between them and their own
 * cache of `context` tokens, in `bytesPerValue`-byte numbers.
 */
export function decodeStep(
  s: TransformerShape,
  options: { readonly context: number; readonly batch: number; readonly bytesPerValue?: number },
  device: Accelerator = H100,
): DecodeStep {
  const b = options.bytesPerValue ?? 2
  const p = parameterCounts(s)
  // The embedding lookup reads one row per token; the head (the embedding matrix itself when tied) is read whole.
  const weightBytes = b * (p.nonEmbedding + s.vocabulary * s.width)
  const bytes = weightBytes + options.batch * options.context * kvBytesPerToken(s, b)
  const flops = options.batch * decodeFlops(s, options.context).total
  const computeTime = flops / device.peakFlops
  const memoryTime = bytes / device.bandwidth
  const stepTime = Math.max(computeTime, memoryTime)
  return {
    flops,
    bytes,
    intensity: flops / bytes,
    computeTime,
    memoryTime,
    stepTime,
    bound: memoryTime >= computeTime ? 'memory' : 'compute',
    tokensPerSecond: options.batch / stepTime,
  }
}

/** A published model: its shape and its published parameter count. */
export interface PublishedShape extends TransformerShape {
  readonly id: string
  readonly label: string
  /** Published total, which may include biases and positional tables the counts above leave out. */
  readonly published: number
}

/** Four models whose sizes are given in their papers. */
export const MODELS: readonly PublishedShape[] = [
  {
    id: 'gpt2',
    label: 'GPT-2 small',
    width: 768,
    layers: 12,
    heads: 12,
    kvHeads: 12,
    ffnWidth: 3072,
    gated: false,
    vocabulary: 50257,
    tied: true,
    published: 124_439_808,
  },
  {
    id: 'llama2-7b',
    label: 'Llama 2 7B',
    width: 4096,
    layers: 32,
    heads: 32,
    kvHeads: 32,
    ffnWidth: 11008,
    gated: true,
    vocabulary: 32000,
    tied: false,
    published: 6_738_415_616,
  },
  {
    id: 'llama3-8b',
    label: 'Llama 3 8B',
    width: 4096,
    layers: 32,
    heads: 32,
    kvHeads: 8,
    ffnWidth: 14336,
    gated: true,
    vocabulary: 128256,
    tied: false,
    published: 8_030_261_248,
  },
  {
    id: 'gpt3',
    label: 'GPT-3 175B',
    width: 12288,
    layers: 96,
    heads: 96,
    kvHeads: 96,
    ffnWidth: 49152,
    gated: false,
    vocabulary: 50257,
    tied: true,
    published: 175e9,
  },
]
