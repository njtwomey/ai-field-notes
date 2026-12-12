/**
 * Noisy copies of the 5 × 7 digit glyphs of the engine's bitmap font: the 35-dimensional data of the UMAP figure.
 */
import { digitFont } from 'omai-engine/datasets'
import { keyFromPath, normal, uniform } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

/**
 * `perClass` copies of each of the digits 0 to `classes − 1`: every pixel of the glyph flipped with probability
 * `flip`, then Gaussian noise of standard deviation `noise` added. Rows of 35 pixels (image rows concatenated), digit
 * by digit, with the digit of each row.
 */
export function glyphDigits(
  seed: string,
  {
    perClass = 20,
    flip = 0.05,
    noise = 0.1,
    classes = 10,
  }: { perClass?: number; flip?: number; noise?: number; classes?: number } = {},
): { x: number[][]; y: number[] } {
  const font = toFlat(digitFont())
  const n = classes * perClass
  const u = toFlat(uniform(keyFromPath(0, seed, 'flips'), [n, 35]))
  const e = toFlat(normal(keyFromPath(0, seed, 'noise'), [n, 35]))
  const y = Array.from({ length: n }, (_, i) => Math.floor(i / perClass))
  const x = y.map((d, i) =>
    Array.from({ length: 35 }, (_, p) => {
      const ink = font[d * 35 + p]
      const v = u[i * 35 + p] < flip ? 1 - ink : ink
      return v + noise * e[i * 35 + p]
    }),
  )
  return { x, y }
}
