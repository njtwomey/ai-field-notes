/**
 * MLP-Mixer pieces for the foundations figures, composed from omai-engine calls: a Mixer block (token-mixing and
 * channel-mixing perceptrons from `mlp`, with `layerNorm` and residual connections), gMLP's spatial gating unit, the
 * patch-by-patch matrix of a convolution (built by applying `conv2d` to one-hot images) and a check of shift
 * equivariance. The block and the gating unit stand in for missing engine modules (MixerBlock and SpatialGatingUnit in
 * omai-engine/nn/blocks; see OMAI_ENGINE_GAPS.md, section foundations-1).
 */

import { conv2d, GELU, layerNorm, Linear, mlp, type Module } from 'omai-engine/nn'
import type { Key } from 'omai-engine/random'
import { add, matmul, mul, reshape, sliceAxis, tensor, toArray, transpose, type Value } from 'omai-engine/tensor'

/** The two perceptrons of a Mixer block for S patches of C channels, with hidden widths DS and DC. */
export type MixerBlockParts = { token: Module; channel: Module; patches: number; channels: number }

/** A Mixer block's perceptrons: token mixing S → DS → S and channel mixing C → DC → C, both with GELU. */
export function mixerBlockParts(
  patches: number,
  channels: number,
  tokenHidden: number,
  channelHidden: number,
  key: Key,
): MixerBlockParts {
  return {
    token: mlp([patches, tokenHidden, patches], { activation: () => new GELU(), key }),
    channel: mlp([channels, channelHidden, channels], { activation: () => new GELU(), key }),
    patches,
    channels,
  }
}

/** Parameters of a Mixer block: both perceptrons and the two layer norms (a scale and a shift per channel each). */
export const mixerBlockParameters = (parts: MixerBlockParts): number =>
  parts.token.parameterCount() + parts.channel.parameterCount() + 4 * parts.channels

/**
 * One Mixer block on a table of patch embeddings `[S, C]`: U = X + token-MLP applied to each column of LayerNorm(X),
 * then Y = U + channel-MLP applied to each row of LayerNorm(U).
 */
export function mixerBlock(parts: MixerBlockParts, x: Value): Value {
  const c = parts.channels
  const u = add(x, transpose(parts.token.forward(transpose(layerNorm(x, c))) as Value))
  return add(u, parts.channel.forward(layerNorm(u, c)) as Value)
}

/**
 * gMLP's spatial gating unit on `[S, 2e]`: split the channels into halves Z₁ and Z₂ and return Z₁ ⊙ (W LayerNorm(Z₂) + b),
 * where W `[S, S]` mixes patches and b `[S]` is a bias per patch.
 */
export function spatialGatingUnit(z: Value, w: Value, b: Value): Value {
  const e = z.shape[1] / 2
  const z1 = sliceAxis(z, 1, 0, e)
  const z2 = layerNorm(sliceAxis(z, 1, e, 2 * e), e)
  return mul(z1, add(matmul(w, z2), reshape(b, [-1, 1])))
}

/**
 * The patch-by-patch matrix of a one-channel convolution on a side × side grid of patches, with circular padding so
 * that every patch has a full neighbourhood: entry (i, j) is the weight output patch i gives input patch j.
 */
export function convolutionMatrix(side: number, kernel: number[][]): number[][] {
  const S = side * side
  const basis = Array.from({ length: S }, (_, j) => [
    Array.from({ length: side }, (_, r) => Array.from({ length: side }, (_, c) => (r * side + c === j ? 1 : 0))),
  ])
  const out = toArray(conv2d(basis, [[kernel]], { padding: 'same', paddingMode: 'circular' })) as number[][][][]
  return Array.from({ length: S }, (_, i) =>
    Array.from({ length: S }, (_, j) => out[j][0][Math.floor(i / side)][i % side]),
  )
}

/** A dense token-mixing matrix S × S as an engine Linear layer initialises it. */
export function tokenMixingMatrix(side: number, key: Key): number[][] {
  const S = side * side
  return toArray(new Linear(S, S, { key, bias: false }).params['weight'] as Value) as number[][]
}

/** A patch image (length side²) shifted by (dx, dy) patches with wrap-around. */
export function shiftPatches(image: readonly number[], side: number, dx: number, dy: number): number[] {
  const mod = (v: number) => ((v % side) + side) % side
  return image.map((_, i) => image[mod(Math.floor(i / side) - dy) * side + mod((i % side) - dx)])
}

/** The largest entry of |M shift(x) − shift(M x)|: zero for a matrix that commutes with shifts. */
export function shiftError(matrix: number[][], side: number, image: readonly number[], dx: number, dy: number): number {
  const apply = (v: readonly number[]) => toArray(matmul(tensor(matrix), tensor([...v]))) as number[]
  const a = apply(shiftPatches(image, side, dx, dy))
  const b = shiftPatches(apply(image), side, dx, dy)
  return a.reduce((m, v, i) => Math.max(m, Math.abs(v - b[i])), 0)
}
