/**
 * Back-of-envelope costs of serving a decoder-only transformer: the memory of its weights and key–value cache at a given
 * precision, and the roofline estimate of its decoding throughput on a device. Sizes are in bytes and a GB is 10⁹ bytes.
 */

/** A decoder-only transformer, for counting. */
export interface TransformerShape {
  /** Parameters N. */
  parameters: number
  /** Transformer blocks L. */
  layers: number
  /** Key–value heads (fewer than query heads under grouped-query attention). */
  kvHeads: number
  /** The size of each head d_h. */
  headDim: number
}

/** A serving configuration. */
export interface ServingSetup {
  /** Bits per weight (16, 8, 4 and so on). */
  weightBits: number
  /** Bits per cached key or value. */
  kvBits: number
  /** Sequences decoded together. */
  batch: number
  /** Tokens held in the cache per sequence. */
  context: number
}

/** A device, for the roofline. */
export interface Device {
  /** Memory in GB. */
  memoryGb: number
  /** Memory bandwidth in GB/s. */
  bandwidthGbs: number
  /** Peak dense throughput in TFLOP/s at the compute precision. */
  tflops: number
}

/** The memory of a served model. */
export interface ServingMemory {
  /** Bytes of weights: N · bits / 8. */
  weights: number
  /** Bytes of KV cache: 2 L h_kv d_h · context · batch · kvBits / 8. */
  kvCache: number
  /** Bytes of weights and cache together. */
  total: number
  /** Whether the total fits the device. */
  fits: boolean
}

/** The memory a served model's weights and key–value cache take; without a device, `fits` is true. */
export function servingMemory(
  model: TransformerShape,
  setup: ServingSetup,
  device?: Pick<Device, 'memoryGb'>,
): ServingMemory {
  const weights = (model.parameters * setup.weightBits) / 8
  const kvCache = (2 * model.layers * model.kvHeads * model.headDim * setup.context * setup.batch * setup.kvBits) / 8
  const total = weights + kvCache
  return { weights, kvCache, total, fits: device ? total <= device.memoryGb * 1e9 : true }
}

/** Decoding throughput bounds of one step (one token for each sequence of the batch). */
export interface DecodeThroughput {
  /** Seconds per step if bound by memory traffic: the weights once and every sequence's full cache. */
  memoryTime: number
  /** Seconds per step if bound by arithmetic: 2N FLOPs per token. */
  computeTime: number
  /** The step time, the larger of the two. */
  stepTime: number
  /** Tokens per second over the batch. */
  tokensPerSecond: number
  /** Which bound is active (memory on a tie). */
  bound: 'memory' | 'compute'
  /** The arithmetic intensity (FLOPs per byte read) of a step. */
  intensity: number
  /** The batch above which decoding becomes compute-bound on this device (ignoring the cache). */
  ridgeBatch: number
}

/**
 * The roofline estimate of decoding throughput: one step reads every weight and every sequence's cache once (the cache
 * taken full, at `context` tokens) and does 2N FLOPs per sequence, and takes the longer of the memory time and the
 * compute time. Decoding turns compute-bound above the ridge batch B* = peak FLOP/s · weight bytes / (bandwidth · 2N).
 */
export function decodeThroughput(model: TransformerShape, setup: ServingSetup, device: Device): DecodeThroughput {
  const mem = servingMemory(model, setup)
  const bytes = mem.weights + mem.kvCache
  const flops = 2 * model.parameters * setup.batch
  const memoryTime = bytes / (device.bandwidthGbs * 1e9)
  const computeTime = flops / (device.tflops * 1e12)
  const stepTime = Math.max(memoryTime, computeTime)
  const ridgeBatch = (device.tflops * 1e12 * mem.weights) / (device.bandwidthGbs * 1e9 * 2 * model.parameters)
  return {
    memoryTime,
    computeTime,
    stepTime,
    tokensPerSecond: setup.batch / stepTime,
    bound: memoryTime >= computeTime ? 'memory' : 'compute',
    intensity: flops / bytes,
    ridgeBatch,
  }
}
