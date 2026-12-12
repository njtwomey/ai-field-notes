/**
 * Paired views of the same objects for a toy CLIP, as plain arrays: each object is a shape (circle, square, triangle or
 * cross), a size (small or large) and a colour (red, green or blue) at a random position and rotation, seen once as a
 * small colour image (view a: three channels of anti-aliased coverage times the colour's RGB value, plus Gaussian
 * pixel noise) and once as a noisy caption (view b: one-hot codes of shape, size and colour plus Gaussian noise). The
 * first `heldOut` shape–colour pairs (red triangles, then blue squares) are never drawn. Draws come from omai
 * `random` keys, object i from `foldIn(key, i)`.
 */
import { foldIn, normal, uniform, type Key } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

export const PAIRED_SHAPES = ['circle', 'square', 'triangle', 'cross'] as const
export const PAIRED_SIZES = ['small', 'large'] as const
export const PAIRED_COLOURS = ['red', 'green', 'blue'] as const
/** The RGB value of each colour; each colour lights every channel a little, so a shape leaves its outline in all three. */
const RGB = [
  [0.9, 0.25, 0.2],
  [0.2, 0.75, 0.3],
  [0.25, 0.35, 0.95],
]
/** The shape–colour pairs held out, in order. */
const HOLD_ORDER: [number, number][] = [
  [2, 0],
  [1, 2],
  [0, 1],
  [3, 0],
  [2, 2],
  [3, 1],
]

/** Whether a point (relative to the centre) is inside the shape of radius r rotated by θ. */
function inside(shape: number, x: number, y: number, r: number, theta: number): boolean {
  const c = Math.cos(theta)
  const s = Math.sin(theta)
  const u = c * x + s * y
  const v = -s * x + c * y
  switch (shape) {
    case 0:
      return x * x + y * y <= r * r
    case 1:
      return Math.max(Math.abs(u), Math.abs(v)) <= 0.78 * r
    case 2:
      for (let k = 0; k < 3; k++) {
        const a = theta + Math.PI / 2 + (2 * Math.PI * k) / 3
        if (-(Math.cos(a) * x + Math.sin(a) * y) > r / 2) return false
      }
      return true
    default: {
      const w = 0.3 * r
      return (Math.abs(u) <= w && Math.abs(v) <= r) || (Math.abs(v) <= w && Math.abs(u) <= r)
    }
  }
}

/** Every combination of shape, size and colour (shape slowest, colour fastest): 24 [shape, size, colour] codes. */
const COMBOS: [number, number, number][] = PAIRED_SHAPES.flatMap((_, sh) =>
  PAIRED_SIZES.flatMap((_, sz) => PAIRED_COLOURS.map((_, co): [number, number, number] => [sh, sz, co])),
)

export interface PairedShapes {
  /** Images, n rows of 3 m² values. */
  a: number[][]
  /** Captions, n rows of 9 values. */
  b: number[][]
  /** Each row's combination (an index into `prototypes`). */
  combination: number[]
  /** 1 for rows of held-out combinations. */
  heldOut: number[]
  /** The 24 noise-free captions. */
  prototypes: number[][]
}

export function pairedShapes(
  key: Key,
  options: { n: number; size?: number; pixelNoise?: number; captionNoise?: number; jitter?: number; heldOut?: number },
): PairedShapes {
  const { n, size = 12, pixelNoise = 0.05, captionNoise = 0.15, jitter = 0.3, heldOut = 2 } = options
  const held = HOLD_ORDER.slice(0, heldOut)
  const isHeld = (c: [number, number, number]) => held.some(([sh, co]) => c[0] === sh && c[2] === co)
  const pool = COMBOS.map((_, k) => k).filter((k) => !isHeld(COMBOS[k]))
  const dB = PAIRED_SHAPES.length + PAIRED_SIZES.length + PAIRED_COLOURS.length
  const sub = [-1 / 3, 0, 1 / 3]
  const px = 2 / size
  const a: number[][] = []
  const b: number[][] = []
  const combination: number[] = []
  const heldOutRow: number[] = []
  for (let i = 0; i < n; i++) {
    const k0 = foldIn(key, i)
    const [u0, u1, u2, u3, u4] = toFlat(uniform(foldIn(k0, 0), [5]))
    const k = pool[Math.min(pool.length - 1, Math.floor(u0 * pool.length))]
    const [sh, sz, co] = COMBOS[k]
    const radius = sz === 0 ? 0.45 + 0.1 * u1 : 0.75 + 0.15 * u1
    const room = jitter * Math.max(0, 0.95 - radius)
    const cx = room * (2 * u2 - 1)
    const cy = room * (2 * u3 - 1)
    const theta = jitter * Math.PI * (2 * u4 - 1)
    const noise = pixelNoise > 0 ? toFlat(normal(foldIn(k0, 1), [3 * size * size], { scale: pixelNoise })) : null
    const image = new Array<number>(3 * size * size)
    for (let row = 0; row < size; row++)
      for (let col = 0; col < size; col++) {
        const x0 = -1 + (col + 0.5) * px
        const y0 = 1 - (row + 0.5) * px
        let hits = 0
        for (const du of sub)
          for (const dv of sub) if (inside(sh, x0 + du * px - cx, y0 + dv * px - cy, radius, theta)) hits++
        for (let c = 0; c < 3; c++) {
          const j = c * size * size + row * size + col
          image[j] = (RGB[co][c] * hits) / 9 + (noise ? noise[j] : 0)
        }
      }
    const capNoise = captionNoise > 0 ? toFlat(normal(foldIn(k0, 2), [dB], { scale: captionNoise })) : null
    const hot = [sh, PAIRED_SHAPES.length + sz, PAIRED_SHAPES.length + PAIRED_SIZES.length + co]
    a.push(image)
    b.push(Array.from({ length: dB }, (_, j) => (hot.includes(j) ? 1 : 0) + (capNoise ? capNoise[j] : 0)))
    combination.push(k)
    heldOutRow.push(isHeld(COMBOS[k]) ? 1 : 0)
  }
  const prototypes = COMBOS.map(([sh, sz, co]) => {
    const hot = [sh, PAIRED_SHAPES.length + sz, PAIRED_SHAPES.length + PAIRED_SIZES.length + co]
    return Array.from({ length: dB }, (_, j) => (hot.includes(j) ? 1 : 0))
  })
  return { a, b, combination, heldOut: heldOutRow, prototypes }
}
