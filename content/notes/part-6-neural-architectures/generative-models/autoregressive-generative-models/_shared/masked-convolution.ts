/**
 * Masked convolutions of PixelCNN and the field of input pixels that one output pixel depends on, for the figures of
 * the PixelCNN note. The kernels are 0/1 masks; the stack is composed from the engine's `conv2d`, and the field is the
 * engine's `effectiveReceptiveField` (the normalised absolute gradient of one output with respect to the input), so a
 * pixel is in the field exactly when its gradient is non-zero. The raster masks are the engine's
 * `blocks.pixelCnnMask` and the gated kernels its `blocks.gatedPixelCnnKernels`; the stacks use unit weights and no gates, so the gradient counts paths, which the engine's
 * trainable `MaskedConv2d` and `GatedMaskedConv` layers (with initialised weights and tanh-sigmoid gates) do not
 * give directly.
 */
import { blocks, conv2d, effectiveReceptiveField } from 'omai-engine/nn'
import { toArray, toFlat, zeros, add, type Value } from 'omai-engine/tensor'

/** Mask A hides the centre pixel (first layer); mask B keeps it (later layers). */
export type MaskType = 'A' | 'B'

/** A plain PixelCNN (one stack of masked k × k convolutions) or gated PixelCNN's vertical and horizontal stacks. */
export type Architecture = 'pixelcnn' | 'gated'

const rowsOf = (kernel: Value): number[][] => (toArray(kernel) as number[][][][])[0]?.[0] ?? []

/**
 * The k × k raster-order mask as rows (the engine's `blocks.pixelCnnMask` for one channel): 1 above the centre row,
 * 1 left of the centre in the centre row, the centre itself only for mask B, 0 elsewhere.
 *
 * @param k - The odd kernel side.
 * @param type - Mask A or B.
 * @returns Rows top first.
 */
export function rasterMask(k: number, type: MaskType): number[][] {
  return rowsOf(blocks.pixelCnnMask(1, 1, k, type))
}

/**
 * The kernels of gated PixelCNN's two stacks (the engine's `blocks.gatedPixelCnnKernels`). The vertical kernel covers
 * the centre row and every row above it, all k columns; its output reaches the horizontal stack only after a shift down
 * by one row, so the horizontal stack sees rows strictly above. The horizontal kernel is one row: the pixels left of the
 * centre, and the centre for mask B.
 *
 * @param k - The odd kernel side.
 * @param type - Mask A (first layer) or B.
 * @returns The vertical kernel (rows top first, k × k with the rows below the centre zero) and the horizontal one (1 × k).
 */
export function gatedKernels(k: number, type: MaskType): { vertical: number[][]; horizontal: number[][] } {
  const kernels = blocks.gatedPixelCnnKernels(k, type)
  return { vertical: rowsOf(kernels.vertical), horizontal: rowsOf(kernels.horizontal) }
}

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
  const a = blocks.gatedPixelCnnKernels(k, 'A')
  const b = blocks.gatedPixelCnnKernels(k, 'B')
  return (x) => {
    let v = conv2d(x, a.vertical, { padding: 'same' })
    let h = add(conv2d(x, a.horizontal, { padding: 'same' }), conv2d(v, a.shiftDown, { padding: 'same' }))
    for (let l = 1; l < layers; l++) {
      v = conv2d(v, a.vertical, { padding: 'same' })
      h = add(conv2d(h, b.horizontal, { padding: 'same' }), conv2d(v, a.shiftDown, { padding: 'same' }))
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
