/**
 * CLIP's softmax loss and SigLIP's sigmoid loss as functions of one batch's N × N matrix of pair logits (images in rows,
 * texts in columns, matching pairs on the diagonal), with their per-pair gradients by engine autodiff, for the
 * softmax-against-sigmoid figure. The losses are omai-engine `clipLoss` and `sigmoidContrastive` (Zhai et al., 2023),
 * which take embeddings: the logit matrix is passed as the image embeddings against the identity as the text
 * embeddings, with scale 1, bias 0 and no normalisation, so their product is the logit matrix itself and the gradient
 * is per logit. `toyBatch` draws unit image and text
 * embeddings that stand in for a trained model's: each object of the paired-shapes world (a shape, a size and a colour)
 * is its three-hot attribute code plus Gaussian noise, drawn separately for the two views.
 */
import { valueAndGrad } from 'omai-engine/autodiff'
import { clipLoss, sigmoidContrastive } from 'omai-engine/losses'
import { foldIn, normal, randint, type Key } from 'omai-engine/random'
import { eye, item, matmul, tensor, toArray, toFlat, transpose, type Value } from 'omai-engine/tensor'
import { decodeCombination } from './object-sounds'

export type PairLoss = 'softmax' | 'sigmoid'

/** The mean of the image-to-text and text-to-image cross-entropies of an N × N logit matrix (CLIP). */
export function softmaxPairLoss(logits: Value, n: number): Value {
  return clipLoss(logits, eye(n), { logitScale: 1, normalise: false })
}

/** The sum over all N² pairs of the binary cross-entropy of "matching or not", divided by N (SigLIP). */
export function sigmoidPairLoss(logits: Value, n: number): Value {
  return sigmoidContrastive(logits, eye(n), { logitScale: 1, bias: 0, normalise: false })
}

export interface PairGradient {
  /** The batch loss. */
  readonly loss: number
  /** N times the gradient of the loss with respect to each logit: the pull (negative) or push (positive) on each pair. */
  readonly grad: number[][]
}

/**
 * The loss and per-pair gradient for cosine similarities `similarity` (N × N), logit scale t and, for the sigmoid loss,
 * bias b: logits t s for the softmax loss and t s + b for the sigmoid loss.
 */
export function pairGradient(
  kind: PairLoss,
  similarity: readonly (readonly number[])[],
  scale: number,
  bias: number,
): PairGradient {
  const n = similarity.length
  const logits = similarity.map((row) => row.map((s) => scale * s + (kind === 'sigmoid' ? bias : 0)))
  const f = (l: Value): Value => (kind === 'softmax' ? softmaxPairLoss(l, n) : sigmoidPairLoss(l, n))
  const { value, grad } = valueAndGrad(f)(tensor(logits))
  return {
    loss: item(value as Value),
    grad: (toArray(grad as Value) as number[][]).map((row) => row.map((g) => n * g)),
  }
}

export interface BatchSweep {
  readonly sizes: number[]
  /** Mean push on one negative pair, per loss. */
  readonly perNegative: Record<PairLoss, number[]>
  /** Mean over anchors of the summed push on an anchor's negatives (its row), per loss. */
  readonly perAnchor: Record<PairLoss, number[]>
}

/** The pushes on negatives for every batch size from 2 to the pool size, each batch the first N pairs of the pool. */
export function batchSweep(similarity: readonly (readonly number[])[], scale: number, bias: number): BatchSweep {
  const sizes: number[] = []
  const perNegative: Record<PairLoss, number[]> = { softmax: [], sigmoid: [] }
  const perAnchor: Record<PairLoss, number[]> = { softmax: [], sigmoid: [] }
  for (let n = 2; n <= similarity.length; n++) {
    const sub = similarity.slice(0, n).map((row) => row.slice(0, n))
    sizes.push(n)
    for (const kind of ['softmax', 'sigmoid'] as const) {
      const { grad } = pairGradient(kind, sub, scale, bias)
      let total = 0
      for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j) total += grad[i][j]
      perNegative[kind].push(total / (n * (n - 1)))
      perAnchor[kind].push(total / n)
    }
  }
  return { sizes, perNegative, perAnchor }
}

export interface ToyBatch {
  /** Unit image embeddings, n × 9. */
  readonly images: number[][]
  /** Unit text embeddings, n × 9. */
  readonly texts: number[][]
  /** Each pair's paired-shapes combination index (0 to 23). */
  readonly combination: number[]
  /** Cosine similarity of image i and text j, n × n. */
  readonly similarity: number[][]
}

/** n image–text pairs of random paired-shapes objects, each view its attribute code plus noise, scaled to unit length. */
export function toyBatch(key: Key, n: number, noise: number): ToyBatch {
  const combination = toFlat(randint(foldIn(key, 0), [n], 0, 24))
  const code = (k: number): number[] => {
    const [shape, size, colour] = decodeCombination(k)
    return Array.from({ length: 9 }, (_, j) => (j === shape || j === 4 + size || j === 6 + colour ? 1 : 0))
  }
  const view = (part: number): number[][] => {
    const eps = toArray(normal(foldIn(key, part), [n, 9], { scale: noise })) as number[][]
    return combination.map((k, i) => {
      const v = code(k).map((c, j) => c + eps[i][j])
      const length = Math.hypot(...v)
      return v.map((x) => x / length)
    })
  }
  const images = view(1)
  const texts = view(2)
  const similarity = toArray(matmul(tensor(images), transpose(tensor(texts)))) as number[][]
  return { images, texts, combination, similarity }
}
