/**
 * Token counts and multiply-add counts for the diffusion-transformer and video-diffusion figures. Pure arithmetic.
 *
 * `transformerMultiplyAdds` stands in for the spec-based transformer cost model the engine lacks (`layerLinearCost`
 * and `attentionCost` in OMAI_ENGINE_GAPS.md, NF-1): per layer and per token, the four attention projections cost
 * 4 d² multiply-adds and a feed-forward block of ratio 4 costs 8 d², and the attention scores and weighted sum cost
 * 2 N d for N tokens. The DiT paper counts multiply-adds the same way, so 118.6 "Gflops" for DiT-XL/2 means
 * 118.6 × 10⁹ multiply-adds.
 */

/** A transformer's width and depth. */
export interface TransformerShape {
  readonly name: string
  /** The hidden width d. */
  readonly width: number
  /** The number of blocks. */
  readonly depth: number
}

/** The DiT configurations of Peebles and Xie (2023), table 1. */
export const DIT_SIZES: readonly TransformerShape[] = [
  { name: 'DiT-S', width: 384, depth: 12 },
  { name: 'DiT-B', width: 768, depth: 12 },
  { name: 'DiT-L', width: 1024, depth: 24 },
  { name: 'DiT-XL', width: 1152, depth: 28 },
]

/** Multiply-adds of one forward pass over N tokens, split into the token-wise linear layers and the attention. */
export function transformerMultiplyAdds(
  shape: TransformerShape,
  tokens: number,
): { linear: number; attention: number } {
  const d = shape.width
  return {
    linear: shape.depth * 12 * tokens * d * d,
    attention: shape.depth * 2 * tokens * tokens * d,
  }
}

/** Parameters of the blocks (12 d² each) and of the adaLN-Zero regressors (a d-to-6d linear map per block). */
export function transformerParameters(shape: TransformerShape): { blocks: number; adaLN: number } {
  const d = shape.width
  return { blocks: shape.depth * 12 * d * d, adaLN: shape.depth * 6 * d * d }
}

/** Tokens of an h × w latent cut into p × p patches. */
export function patchTokens(height: number, width: number, patch: number): number {
  return Math.ceil(height / patch) * Math.ceil(width / patch)
}

/** A video and how it is compressed and cut into tokens. */
export interface VideoSetup {
  readonly seconds: number
  readonly fps: number
  /** Frame height and width in pixels. */
  readonly height: number
  readonly width: number
  /** Downsampling of the autoencoder along each spatial axis and along time. */
  readonly spatial: number
  readonly temporal: number
  /** Spatial patch side of the transformer (no patching along time). */
  readonly patch: number
}

/**
 * The latent shape and token count of a video, and the number of query-key pairs per attention layer for full
 * space-time attention and for factorised attention (spatial within each latent frame, then temporal at each patch
 * position).
 *
 * @param v - The setup.
 * @returns Frames, latent frames, latent height and width, tokens and attention pairs.
 */
export function videoTokens(v: VideoSetup) {
  const frames = Math.round(v.seconds * v.fps)
  const latentFrames = Math.max(1, Math.ceil(frames / v.temporal))
  const latentHeight = Math.ceil(v.height / v.spatial)
  const latentWidth = Math.ceil(v.width / v.spatial)
  const perFrame = patchTokens(latentHeight, latentWidth, v.patch)
  const tokens = perFrame * latentFrames
  return {
    frames,
    latentFrames,
    latentHeight,
    latentWidth,
    perFrame,
    tokens,
    fullPairs: tokens * tokens,
    factorisedPairs: latentFrames * perFrame * perFrame + perFrame * latentFrames * latentFrames,
  }
}
