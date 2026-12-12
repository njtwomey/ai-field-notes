/**
 * Masked convolutions of PixelCNN and the field of input pixels that one output pixel depends on, for the figures of
 * the PixelCNN note. The kernels are 0/1 masks; the stack is composed from the engine's `conv2d`, and the field is the
 * engine's `effectiveReceptiveField` (the normalised absolute gradient of one output with respect to the input), so a
 * pixel is in the field exactly when its gradient is non-zero. The raster masks are the engine's
 * `blocks.pixelCnnMask`; the stacks use unit weights and no gates, so the gradient counts paths, which the engine's
 * trainable `MaskedConv2d` and `GatedMaskedConv` layers (with initialised weights and tanh-sigmoid gates) do not
 * give directly.
 */
import { blocks, conv2d, effectiveReceptiveField } from 'omai-engine/nn'
import { fromStorage, toArray, toFlat, zeros, add, type Value } from 'omai-engine/tensor'

/** Mask A hides the centre pixel (first layer); mask B keeps it (later layers). */
export type MaskType = 'A' | 'B'

/** A plain PixelCNN (one stack of masked k × k convolutions) or gated PixelCNN's vertical and horizontal stacks. */
export type Architecture = 'pixelcnn' | 'gated'

/**
 * The k × k raster-order mask as rows (the engine's `blocks.pixelCnnMask` for one channel): 1 above the centre row,
 * 1 left of the centre in the centre row, the centre itself only for mask B, 0 elsewhere.
 *
 * @param k - The odd kernel side.
 * @param type - Mask A or B.
 * @returns Rows top first.
 */
export function rasterMask(k: number, type: MaskType): number[][] {
  return (toArray(blocks.pixelCnnMask(1, 1, k, type)) as number[][][][])[0]?.[0] ?? []
}

/**
 * The kernels of gated PixelCNN's two stacks. The vertical kernel covers the centre row and every row above it, all
 * k columns; its output reaches the horizontal stack only after a shift down by one row, so the horizontal stack sees
 * rows strictly above. The horizontal kernel is one row: the pixels left of the centre, and the centre for mask B.
 *
 * @param k - The odd kernel side.
 * @param type - Mask A (first layer) or B.
 * @returns The vertical kernel (rows top first, k × k with the rows below the centre zero) and the horizontal one (1 × k).
 */
export function gatedKernels(k: number, type: MaskType): { vertical: number[][]; horizontal: number[][] } {
  const c = (k - 1) / 2
  return {
    vertical: Array.from({ length: k }, (_, r) => Array.from({ length: k }, () => (r <= c ? 1 : 0))),
    horizontal: [Array.from({ length: k }, (_, s) => (s < c || (s === c && type === 'B') ? 1 : 0))],
  }
}

const kernel = (rows: readonly (readonly number[])[]): Value =>
  fromStorage(Float64Array.from(rows.flat()), [1, 1, rows.length, rows[0]?.length ?? 0], 'float64')

/** A 3 × 1 kernel that moves a feature map down by one row: output row r reads input row r − 1. */
const SHIFT_DOWN = kernel([[1], [0], [0]])

/**
 * The network as a function of a [1, 1, n, n] image: `layers` masked convolutions with unit weights and no
 * nonlinearity, so the gradient of an output counts the paths from each input pixel.
 */
export function pixelStack(architecture: Architecture, k: number, layers: number): (x: Value) => Value {
  if (architecture === 'pixelcnn') {
    const first = blocks.pixelCnnMask(1, 1, k, 'A')
    const rest = blocks.pixelCnnMask(1, 1, k, 'B')
    return (x) => {
      let h = conv2d(x, first, { padding: 'same' })
      for (let l = 1; l < layers; l++) h = conv2d(h, rest, { padding: 'same' })
      return h
    }
  }
  const a = gatedKernels(k, 'A')
  const b = gatedKernels(k, 'B')
  const vertical = kernel(a.vertical)
  const hA = kernel(a.horizontal)
  const hB = kernel(b.horizontal)
  return (x) => {
    let v = conv2d(x, vertical, { padding: 'same' })
    let h = add(conv2d(x, hA, { padding: 'same' }), conv2d(v, SHIFT_DOWN, { padding: 'same' }))
    for (let l = 1; l < layers; l++) {
      v = conv2d(v, vertical, { padding: 'same' })
      h = add(conv2d(h, hB, { padding: 'same' }), conv2d(v, SHIFT_DOWN, { padding: 'same' }))
    }
    return h
  }
}

/** What one output pixel of an n × n image sees. Grids are rows top first. */
export interface DependencyField {
  /** The share of the output's gradient from each input pixel (0 where it does not depend on the pixel). */
  readonly weight: number[][]
  /** Pixels before the target in raster order that the output reads. */
  readonly seen: number
  /** Pixels before the target, inside the window the stack could reach, that the output never reads. */
  readonly blind: boolean[][]
  readonly blindCount: number
  /** Pixels at or after the target that the output reads: zero for a correct mask. */
  readonly leaks: number
}

/**
 * The input pixels that output pixel (row, col) depends on.
 *
 * @param architecture - Plain or gated PixelCNN.
 * @param n - The image side.
 * @param k - The odd kernel side.
 * @param layers - The number of masked layers.
 * @param row - The target row (0 at the top).
 * @param col - The target column.
 * @returns The field, its blind spot and a causality check.
 */
export function dependencyField(
  architecture: Architecture,
  n: number,
  k: number,
  layers: number,
  row: number,
  col: number,
): DependencyField {
  const f = pixelStack(architecture, k, layers)
  const flat = toFlat(effectiveReceptiveField(f, zeros([1, 1, n, n]), row * n + col))
  const reach = (layers * (k - 1)) / 2
  const weight: number[][] = []
  const blind: boolean[][] = []
  let seen = 0
  let blindCount = 0
  let leaks = 0
  for (let r = 0; r < n; r++) {
    const wr: number[] = []
    const br: boolean[] = []
    for (let c = 0; c < n; c++) {
      const w = flat[r * n + c] ?? 0
      const before = r < row || (r === row && c < col)
      const inWindow = r >= row - reach && Math.abs(c - col) <= reach
      wr.push(w)
      const isBlind = before && inWindow && w === 0
      br.push(isBlind)
      if (w > 0 && before) seen++
      if (w > 0 && !before) leaks++
      if (isBlind) blindCount++
    }
    weight.push(wr)
    blind.push(br)
  }
  return { weight, seen, blind, blindCount, leaks }
}
