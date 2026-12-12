/**
 * The cost of a network given as a tree of layer specs: parameters, multiply-adds, output shapes, weight layers on the
 * longest path and the theoretical receptive field, for the cost explorers of this sub-chapter. Every plain layer is
 * counted by omai-engine's `layerCost`; this module adds the blocks the explorers need on top of it: `add` (a residual
 * sum), `concat` (Inception and DenseNet), `gate` (squeeze-and-excitation), depthwise layers, global pooling,
 * PyTorch's ceiling mode for pooling and ConvNeXt's per-channel layer scale.
 *
 * Counting conventions, as the published tables and the figures' captions use them: multiply-adds are those of
 * convolution and dense layers only (normalisation, activations, pooling, sums and gates are not counted, so a `norm`
 * layer keeps its 2C parameters and adds no multiply-adds); a dense layer reads its whole input flattened; `same`
 * padding keeps ⌈n / s⌉ positions. The receptive field grows by r ← r + (e − 1) j, j ← j s per spatial axis for a layer
 * of extent e and stride s, takes the widest branch of a sum or concatenation, and becomes the whole input (Infinity)
 * after a dense layer or global pooling.
 */
import { layerCost as engineLayerCost, type LayerSpec as EngineLayerSpec } from 'omai-engine/nn'

/** One integer for every spatial axis, or one per axis. */
export type PerAxis = number | readonly number[]

type Labelled = { label?: string }

/** A convolution; its input channels come from the input shape. */
export type ConvLayer = Labelled & {
  kind: 'conv'
  out: number
  kernel: PerAxis
  stride?: PerAxis
  /** Zeros per side, or `same` (an odd kernel extent), which keeps ⌈n / s⌉ positions. Default 0. */
  padding?: PerAxis | 'same'
  dilation?: PerAxis
  groups?: number
  bias?: boolean
}

/** A depthwise convolution: one filter per input channel, `multiplier` outputs per channel. */
export type DepthwiseLayer = Labelled & {
  kind: 'depthwise'
  kernel: PerAxis
  stride?: PerAxis
  padding?: PerAxis | 'same'
  dilation?: PerAxis
  multiplier?: number
  bias?: boolean
}

/** Max or average pooling; `ceil` is PyTorch's ceiling mode for the output size. */
export type PoolLayer = Labelled & {
  kind: 'pool'
  kernel: PerAxis
  stride?: PerAxis
  padding?: PerAxis
  ceil?: boolean
}
export type GlobalPoolLayer = Labelled & { kind: 'globalPool' }
/** A fully connected layer on the flattened input. */
export type DenseLayer = Labelled & { kind: 'dense'; out: number; bias?: boolean }
/** Batch, layer or group normalisation with a per-channel scale and shift: 2C parameters. */
export type NormLayer = Labelled & { kind: 'norm'; affine?: boolean }
/** A learned per-channel scale (ConvNeXt's layer scale): C parameters. */
export type ChannelScaleLayer = Labelled & { kind: 'channelScale' }
export type ElementwiseLayer = Labelled & { kind: 'activation' }
export type SequenceLayer = Labelled & { kind: 'sequence'; layers: readonly LayerSpec[] }
/** The sum of the branch outputs (an empty branch is the identity). */
export type AddLayer = Labelled & { kind: 'add'; branches: readonly (readonly LayerSpec[])[] }
/** The branch outputs concatenated along channels. */
export type ConcatLayer = Labelled & { kind: 'concat'; branches: readonly (readonly LayerSpec[])[] }
/** The input multiplied channelwise by the branch's [C, 1, …, 1] output; off the main path, so depth 0. */
export type GateLayer = Labelled & { kind: 'gate'; branch: readonly LayerSpec[] }

export type LayerSpec =
  | ConvLayer
  | DepthwiseLayer
  | PoolLayer
  | GlobalPoolLayer
  | DenseLayer
  | NormLayer
  | ChannelScaleLayer
  | ElementwiseLayer
  | SequenceLayer
  | AddLayer
  | ConcatLayer
  | GateLayer

/** The theoretical receptive field after a layer, per spatial axis (Infinity once global). */
export type FieldSpan = { size: number[]; jump: number[] }

export type LayerCost = {
  params: number
  /** Multiply-adds of convolution and dense layers for one input. */
  multiplies: number
  outputShape: number[]
  /** Weight layers (convolution, depthwise, dense) on the longest path. */
  depth: number
  receptiveField: FieldSpan
}

export type NetworkCost = LayerCost & { layers: (LayerCost & { label: string; inputShape: number[] })[] }

const perAxis = (v: PerAxis | undefined, dims: number, fallback: number): number[] =>
  Array.from({ length: dims }, (_, i) => (v === undefined ? fallback : typeof v === 'number' ? v : (v[i] ?? fallback)))

const product = (xs: readonly number[]): number => xs.reduce((a, b) => a * b, 1)

const grow = (rf: FieldSpan, extent: readonly number[], stride: readonly number[]): FieldSpan => ({
  size: rf.size.map((r, i) => r + ((extent[i] ?? 1) - 1) * (rf.jump[i] ?? 1)),
  jump: rf.jump.map((j, i) => j * (stride[i] ?? 1)),
})

const globalField = (rf: FieldSpan): FieldSpan => ({
  size: rf.size.map(() => Infinity),
  jump: rf.jump.map(() => Infinity),
})

const widest = (fields: readonly FieldSpan[]): FieldSpan => ({
  size: (fields[0]?.size ?? []).map((_, i) => Math.max(...fields.map((f) => f.size[i] ?? 0))),
  jump: (fields[0]?.jump ?? []).map((_, i) => Math.max(...fields.map((f) => f.jump[i] ?? 0))),
})

const sameShape = (a: readonly number[], b: readonly number[]): boolean =>
  a.length === b.length && a.every((v, i) => v === b[i])

/** A convolution on omai-engine's `layerCost`, with `same` padding turned into the symmetric padding of an odd extent. */
function convolution(spec: ConvLayer | DepthwiseLayer, input: readonly number[], rf: FieldSpan): LayerCost {
  const [channels = 0, ...spatial] = input
  const dims = spatial.length
  const kernel = perAxis(spec.kernel, dims, 1)
  const stride = perAxis(spec.stride, dims, 1)
  const dilation = perAxis(spec.dilation, dims, 1)
  const extent = kernel.map((k, i) => (dilation[i] ?? 1) * (k - 1) + 1)
  let padding: number[]
  if (spec.padding === 'same') {
    if (extent.some((e) => e % 2 === 0)) throw new Error('networkCost: same padding needs an odd kernel extent')
    padding = extent.map((e) => (e - 1) / 2)
  } else padding = perAxis(spec.padding, dims, 0)
  const depthwise = spec.kind === 'depthwise'
  const engine: EngineLayerSpec = {
    kind: 'conv',
    outChannels: depthwise ? channels * (spec.multiplier ?? 1) : spec.out,
    kernel,
    stride,
    padding,
    dilation,
    groups: depthwise ? channels : (spec.groups ?? 1),
    bias: spec.bias ?? true,
  }
  const c = engineLayerCost(engine, input)
  return {
    params: c.params,
    multiplies: c.multiplyAdds,
    outputShape: [...c.outputShape],
    depth: 1,
    receptiveField: grow(rf, extent, stride),
  }
}

/** Pooling: omai-engine's `layerCost` for the floor rule; PyTorch's ceiling mode (no window starting in the padding) here. */
function pooling(spec: PoolLayer, input: readonly number[], rf: FieldSpan): LayerCost {
  const [channels = 0, ...spatial] = input
  const dims = spatial.length
  const kernel = perAxis(spec.kernel, dims, 1)
  const stride = spec.stride === undefined ? kernel : perAxis(spec.stride, dims, 1)
  const padding = perAxis(spec.padding, dims, 0)
  let outputShape: number[]
  if (spec.ceil === true) {
    outputShape = [
      channels,
      ...spatial.map((n, i) => {
        const s = stride[i] ?? 1
        const p = padding[i] ?? 0
        let m = Math.ceil((n + 2 * p - (kernel[i] ?? 1)) / s) + 1
        if ((m - 1) * s >= n + p) m -= 1
        if (m < 1) throw new Error(`networkCost: a window of ${kernel[i]} does not fit ${n}`)
        return m
      }),
    ]
  } else {
    outputShape = [...engineLayerCost({ kind: 'pool', kernel, stride, padding }, input).outputShape]
  }
  return { params: 0, multiplies: 0, outputShape, depth: 0, receptiveField: grow(rf, kernel, stride) }
}

function walk(spec: LayerSpec, input: readonly number[], rf: FieldSpan): LayerCost {
  const channels = input[0] ?? 0
  switch (spec.kind) {
    case 'conv':
    case 'depthwise':
      return convolution(spec, input, rf)
    case 'pool':
      return pooling(spec, input, rf)
    case 'globalPool': {
      const c = engineLayerCost({ kind: 'adaptivePool', output: 1 }, input)
      return { params: 0, multiplies: 0, outputShape: [...c.outputShape], depth: 0, receptiveField: globalField(rf) }
    }
    case 'dense': {
      const c = engineLayerCost({ kind: 'dense', outFeatures: spec.out, bias: spec.bias ?? true }, [product(input)])
      return {
        params: c.params,
        multiplies: c.multiplyAdds,
        outputShape: [...c.outputShape],
        depth: 1,
        receptiveField: globalField(rf),
      }
    }
    case 'norm': {
      // The parameters from the engine; the per-element scale and shift are not counted as multiply-adds.
      const c = engineLayerCost({ kind: 'norm', over: 'channel', affine: spec.affine ?? true }, input)
      return { params: c.params, multiplies: 0, outputShape: [...input], depth: 0, receptiveField: rf }
    }
    case 'channelScale':
      return { params: channels, multiplies: 0, outputShape: [...input], depth: 0, receptiveField: rf }
    case 'activation':
      return { params: 0, multiplies: 0, outputShape: [...input], depth: 0, receptiveField: rf }
    case 'sequence':
      return chain(spec.layers, input, rf)
    case 'add':
    case 'concat': {
      const results = spec.branches.map((b) => chain(b, input, rf))
      const first = results[0]?.outputShape
      if (first === undefined) throw new Error(`networkCost: ${spec.kind} needs at least one branch`)
      for (const r of results) {
        const ok =
          spec.kind === 'add' ? sameShape(r.outputShape, first) : sameShape(r.outputShape.slice(1), first.slice(1))
        if (!ok) throw new Error(`networkCost: ${spec.kind} branch shapes [${r.outputShape}] and [${first}] differ`)
      }
      const outChannels =
        spec.kind === 'add' ? (first[0] ?? 0) : results.reduce((s, r) => s + (r.outputShape[0] ?? 0), 0)
      return {
        params: results.reduce((s, r) => s + r.params, 0),
        multiplies: results.reduce((s, r) => s + r.multiplies, 0),
        outputShape: [outChannels, ...first.slice(1)],
        depth: Math.max(...results.map((r) => r.depth)),
        receptiveField: widest(results.map((r) => r.receptiveField)),
      }
    }
    case 'gate': {
      const r = chain(spec.branch, input, rf)
      if (r.outputShape[0] !== channels || r.outputShape.slice(1).some((v) => v !== 1))
        throw new Error(`networkCost: gate branch output [${r.outputShape}] is not [${channels}, 1, …]`)
      return {
        params: r.params,
        multiplies: r.multiplies,
        outputShape: [...input],
        depth: 0,
        receptiveField: widest([rf, r.receptiveField]),
      }
    }
  }
}

function chain(layers: readonly LayerSpec[], input: readonly number[], rf: FieldSpan): LayerCost {
  let shape = [...input]
  let field = rf
  let params = 0
  let multiplies = 0
  let depth = 0
  for (const layer of layers) {
    const r = walk(layer, shape, field)
    params += r.params
    multiplies += r.multiplies
    depth += r.depth
    shape = r.outputShape
    field = r.receptiveField
  }
  return { params, multiplies, outputShape: shape, depth, receptiveField: field }
}

const startField = (input: readonly number[]): FieldSpan => ({
  size: input.slice(1).map(() => 1),
  jump: input.slice(1).map(() => 1),
})

/** The cost of one layer or block on an input shape [C, …], channels first. */
export function layerCost(spec: LayerSpec, input: readonly number[]): LayerCost {
  return walk(spec, input, startField(input))
}

/** The cost of a network (a list of specs applied in order), in total and per top-level entry. */
export function networkCost(layers: readonly LayerSpec[], input: readonly number[]): NetworkCost {
  let shape = [...input]
  let field = startField(input)
  const rows: NetworkCost['layers'] = []
  layers.forEach((layer, i) => {
    const r = walk(layer, shape, field)
    rows.push({ ...r, label: layer.label ?? `${layer.kind} ${i + 1}`, inputShape: shape })
    shape = r.outputShape
    field = r.receptiveField
  })
  return {
    params: rows.reduce((s, r) => s + r.params, 0),
    multiplies: rows.reduce((s, r) => s + r.multiplies, 0),
    outputShape: shape,
    depth: rows.reduce((s, r) => s + r.depth, 0),
    receptiveField: field,
    layers: rows,
  }
}
