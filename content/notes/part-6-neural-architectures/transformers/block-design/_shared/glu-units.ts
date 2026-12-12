/**
 * Gated feed-forward units for the block-design figures: the output phi(a) b of one hidden unit with gate
 * pre-activation a and linear value b, for each GLU variant, computed with the engine's gated activations; and the
 * parameter counts behind the 8d/3 hidden-width convention.
 */
import { geglu, gelu, glu, reglu, silu, swiglu } from 'omai-engine/nn'
import { mul, relu, sigmoid, toFlat } from 'omai-engine/tensor'

export type Variant = 'relu' | 'glu' | 'reglu' | 'geglu' | 'swiglu' | 'bilinear'

export const VARIANTS: { value: Variant; label: string }[] = [
  { value: 'relu', label: 'ReLU, ungated' },
  { value: 'glu', label: 'GLU (sigmoid)' },
  { value: 'reglu', label: 'ReGLU' },
  { value: 'geglu', label: 'GEGLU' },
  { value: 'swiglu', label: 'SwiGLU' },
  { value: 'bilinear', label: 'bilinear' },
]

/**
 * Unit outputs for pairs (a, b): phi(a) b for the gated variants, max(0, a) for the ungated ReLU unit (which has no
 * linear value). The engine's gated activations take the concatenated halves of one vector; GLU gates its second half.
 */
export function unitOutputs(variant: Variant, a: readonly number[], b: readonly number[]): number[] {
  const pairs = (first: readonly number[], second: readonly number[]) => first.map((v, i) => [v, second[i] ?? 0])
  switch (variant) {
    case 'relu':
      return Array.from(toFlat(relu([...a])))
    case 'glu':
      return Array.from(toFlat(glu(pairs(b, a))))
    case 'reglu':
      return Array.from(toFlat(reglu(pairs(a, b))))
    case 'geglu':
      return Array.from(toFlat(geglu(pairs(a, b))))
    case 'swiglu':
      return Array.from(toFlat(swiglu(pairs(a, b))))
    default:
      return Array.from(toFlat(mul([...a], [...b])))
  }
}

/** The gate function phi(a) of each variant (the identity for the bilinear layer, max(0, a) for the ReLU unit). */
export function gateCurve(variant: Variant, a: readonly number[]): number[] {
  switch (variant) {
    case 'glu':
      return Array.from(toFlat(sigmoid([...a])))
    case 'relu':
    case 'reglu':
      return Array.from(toFlat(relu([...a])))
    case 'geglu':
      return Array.from(toFlat(gelu([...a])))
    case 'swiglu':
      return Array.from(toFlat(silu([...a])))
    default:
      return [...a]
  }
}

/** A grid of unit outputs, rows over b (row 0 at the bottom) and columns over a. */
export function unitGrid(variant: Variant, as: readonly number[], bs: readonly number[]): number[][] {
  const flatA = bs.flatMap(() => as)
  const flatB = bs.flatMap((b) => as.map(() => b))
  const out = unitOutputs(variant, flatA, flatB)
  return bs.map((_, r) => out.slice(r * as.length, (r + 1) * as.length))
}

/** Feed-forward parameters of width d and hidden width h: two matrices for ReLU, three for a gated layer. */
export const ffnParameters = (d: number, h: number, gated: boolean) => (gated ? 3 : 2) * d * h

/** The gated hidden width that matches a 4d ReLU layer, 8d/3, rounded up to a multiple of `multiple`. */
export const matchedWidth = (d: number, multiple: number) => Math.ceil((8 * d) / 3 / multiple) * multiple
