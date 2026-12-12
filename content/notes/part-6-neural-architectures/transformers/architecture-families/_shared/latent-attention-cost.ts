/**
 * Attention-score counts of a Perceiver against a transformer that self-attends over its whole input, for the figure of
 * the note on Perceivers and latent bottlenecks. A score is one query-key dot product; each costs $2 d_k$ FLOPs per
 * head, and a score matrix holds one number per score. The counts are closed forms and leave out the projections, which
 * are linear in the number of positions in both architectures.
 */

/** The shape of a Perceiver encoder. */
export interface PerceiverShape {
  /** Latent vectors, $M$. */
  readonly latents: number
  /** Cross-attends to the input, $C$. */
  readonly crossAttends: number
  /** Latent self-attention layers after each cross-attend, $S$. */
  readonly latentLayers: number
}

/** Attention layers of the Perceiver, $C (1 + S)$: the depth of the full-attention model it is compared with. */
export const attentionLayers = (p: PerceiverShape) => p.crossAttends * (1 + p.latentLayers)

/** Scores of one self-attention layer over $n$ positions: $n^2$. */
export const selfScores = (n: number) => n * n

/** Scores of one cross-attend from $M$ latents to $n$ inputs: $Mn$. */
export const crossScores = (p: PerceiverShape, n: number) => p.latents * n

/** Scores of the whole Perceiver encoder on $n$ inputs, split into its cross-attends and its latent layers. */
export function perceiverScores(p: PerceiverShape, n: number): { cross: number; latent: number; total: number } {
  const cross = p.crossAttends * crossScores(p, n)
  const latent = p.crossAttends * p.latentLayers * selfScores(p.latents)
  return { cross, latent, total: cross + latent }
}

/** Scores of a transformer with as many attention layers as the Perceiver, each over all $n$ inputs. */
export const fullScores = (p: PerceiverShape, n: number) => attentionLayers(p) * selfScores(n)

/**
 * The input length at which the two counts are equal. $L n^2 = C M n + C S M^2$ with $L = C (1 + S)$ has the positive
 * root $n = M$: below it full attention needs fewer scores, above it the Perceiver does.
 */
export const breakEven = (p: PerceiverShape) => p.latents
