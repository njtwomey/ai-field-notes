/**
 * The geometry of the modality gap (Liang et al., 2022) for the figure of the modality-gap note, from engine tensor
 * calls: the gap vector Δ (the mean of the unit image embeddings minus the mean of the unit text embeddings), how
 * tightly each modality clusters (its cone), the shift that moves every image by −(λ/2)Δ and every text by +(λ/2)Δ
 * before renormalising (λ = 1 closes the gap, λ = −1 doubles it), what the shift does to zero-shot accuracy and to
 * mixed-modality neighbours, and a 2-D view: the coordinate along the gap and along the main direction across it.
 */
import { eigh } from 'omai-engine/numerics/linalg'
import { argmax, matmul, mean, sub, tensor, toArray, toFlat, transpose } from 'omai-engine/tensor'

type Rows = readonly (readonly number[])[]

/** The test embeddings of one checkpoint, with the classes of the test objects. */
export interface GapView {
  /** Unit image embeddings, n × D. */
  readonly images: number[][]
  /** Unit embeddings of the images' captions, n × D. */
  readonly texts: number[][]
  /** Unit embeddings of the 24 noise-free captions, one per object class. */
  readonly prototypes: number[][]
  /** Each test object's class, an index into `prototypes`. */
  readonly combination: readonly number[]
  /** 1 for objects of classes never seen in training. */
  readonly heldOut: readonly number[]
}

export interface GapStats {
  /** The gap distance ‖Δ‖. */
  readonly gap: number
  /** Mean cosine similarity of two different images, and of two different texts. */
  readonly imageCone: number
  readonly textCone: number
  /** Mean cosine similarity of an image and its own caption. */
  readonly matched: number
}

export interface ShiftMetrics {
  readonly lambda: number
  /** The gap distance and the mean similarity of an image and its own caption after the shift. */
  readonly gap: number
  readonly matched: number
  /** Share of seen-class images whose nearest class caption is their own class. */
  readonly zeroShot: number
  /** Share of captions among each image's 10 nearest neighbours in the pool of all other images and all captions. */
  readonly captionShare: number
}

const unit = (v: readonly number[]): number[] => {
  const length = Math.hypot(...v) || 1
  return v.map((x) => x / length)
}

/** Δ = mean image embedding − mean text embedding. */
export function gapVector(images: Rows, texts: Rows): number[] {
  return toFlat(sub(mean(tensor(images as number[][]), 0), mean(tensor(texts as number[][]), 0)))
}

/** Mean of the off-diagonal entries of a square matrix, and of its diagonal. */
function offAndOn(m: number[][]): { off: number; on: number } {
  let off = 0
  let on = 0
  m.forEach((row, i) =>
    row.forEach((v, j) => {
      if (i === j) on += v
      else off += v
    }),
  )
  const n = m.length
  return { off: off / (n * (n - 1)), on: on / n }
}

export function gapStats(images: Rows, texts: Rows): GapStats {
  const X = tensor(images as number[][])
  const Y = tensor(texts as number[][])
  const gap = Math.hypot(...gapVector(images, texts))
  const xx = toArray(matmul(X, transpose(X))) as number[][]
  const yy = toArray(matmul(Y, transpose(Y))) as number[][]
  const xy = toArray(matmul(X, transpose(Y))) as number[][]
  return { gap, imageCone: offAndOn(xx).off, textCone: offAndOn(yy).off, matched: offAndOn(xy).on }
}

/** Every image moved by −(λ/2)Δ and every text (and class caption) by +(λ/2)Δ, then scaled back to unit length. */
export function shiftByGap(view: GapView, lambda: number): GapView {
  const delta = gapVector(view.images, view.texts)
  const move = (rows: Rows, sign: number) => rows.map((v) => unit(v.map((x, k) => x + (sign * lambda * delta[k]) / 2)))
  return {
    ...view,
    images: move(view.images, -1),
    texts: move(view.texts, 1),
    prototypes: move(view.prototypes, 1),
  }
}

/** How many of the k largest entries of a row lie at index `from` or beyond (a running top-k of the row). */
function countTopFrom(row: readonly number[], k: number, from: number): number {
  const best: { v: number; j: number }[] = []
  row.forEach((v, j) => {
    if (best.length < k || v > best[best.length - 1].v) {
      best.push({ v, j })
      best.sort((p, q) => q.v - p.v)
      if (best.length > k) best.pop()
    }
  })
  return best.filter((b) => b.j >= from).length
}

/** The gap, matched similarity, zero-shot accuracy and the caption share of image neighbourhoods after a shift by λ. */
export function shiftMetrics(view: GapView, lambda: number): ShiftMetrics {
  const shifted = shiftByGap(view, lambda)
  const n = shifted.images.length
  const X = tensor(shifted.images)
  const predicted = toFlat(argmax(matmul(X, transpose(tensor(shifted.prototypes))), 1))
  let right = 0
  let seen = 0
  for (let i = 0; i < n; i++)
    if (!view.heldOut[i]) {
      seen++
      if (predicted[i] === view.combination[i]) right++
    }
  // Each image's neighbours among the other images (columns 0 to n − 1, itself excluded) and all captions (n to 2n − 1).
  const xx = toArray(matmul(X, transpose(X))) as number[][]
  const xy = toArray(matmul(X, transpose(tensor(shifted.texts)))) as number[][]
  let captions = 0
  xx.forEach((row, i) => {
    captions += countTopFrom([...row.map((v, j) => (i === j ? -Infinity : v)), ...xy[i]], 10, n)
  })
  return {
    lambda,
    gap: Math.hypot(...gapVector(shifted.images, shifted.texts)),
    matched: xy.reduce((s, row, i) => s + row[i], 0) / n,
    zeroShot: seen ? right / seen : NaN,
    captionShare: captions / (10 * n),
  }
}

/**
 * 2-D coordinates of the images and texts: along the unit gap direction, and along the leading principal direction of
 * all the embeddings once their component along the gap is removed (engine `eigh` of the D × D covariance).
 */
export function gapPlane(images: Rows, texts: Rows): { image: [number[], number[]]; text: [number[], number[]] } {
  const delta = gapVector(images, texts)
  const g = unit(delta)
  const along = (v: readonly number[]) => v.reduce((s, x, k) => s + x * g[k], 0)
  const rest = [...images, ...texts].map((v) => {
    const a = along(v)
    return v.map((x, k) => x - a * g[k])
  })
  const centred = toArray(sub(tensor(rest), mean(tensor(rest), 0))) as number[][]
  const C = tensor(centred)
  const covariance = toArray(matmul(transpose(C), C)) as number[][]
  const vectors = toArray(eigh(covariance).eigenvectors) as number[][]
  const d = covariance.length
  const top = vectors.map((row) => row[d - 1])
  const across = (v: readonly number[]) => v.reduce((s, x, k) => s + x * top[k], 0)
  return {
    image: [images.map(along), images.map(across)],
    text: [texts.map(along), texts.map(across)],
  }
}
