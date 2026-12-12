/**
 * Paired shapes for the tiny CLIP: each object is a shape (circle, square, triangle or cross), a size (small or large)
 * and a colour (red, green or blue) at a random position and rotation, seen twice: view `a` is an m × m RGB image
 * (channel-major: the shape's anti-aliased coverage times its colour's RGB, plus Gaussian pixel noise) and view `b` is
 * its caption, the one-hot codes of shape, size and colour (4 + 2 + 3 = 9 entries) plus Gaussian noise. The first
 * `heldOut` shape–colour pairs (red triangles, blue squares, green circles, red crosses, blue triangles, green crosses)
 * are left out of `include: 'seen'` data. Drawn from omai-engine/random.
 */
import { keyFromPath, normal, uniform } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

export const PAIRED_SHAPES = ['circle', 'square', 'triangle', 'cross'] as const
export const PAIRED_SIZES = ['small', 'large'] as const
export const PAIRED_COLOURS = ['red', 'green', 'blue'] as const
/** Each colour lights every channel a little, so a shape leaves its outline in all three channels. */
const PAIRED_RGB: readonly (readonly [number, number, number])[] = [
  [0.9, 0.25, 0.2],
  [0.2, 0.75, 0.3],
  [0.25, 0.35, 0.95],
]
/** Shape–colour pairs in the order `heldOut` takes them. */
const HOLD_ORDER: readonly (readonly [number, number])[] = [
  [2, 0],
  [1, 2],
  [0, 1],
  [3, 0],
  [2, 2],
  [3, 1],
]

export interface PairedShapesOptions {
  n: number
  /** Image side in pixels (default 12). */
  size?: number
  pixelNoise?: number
  captionNoise?: number
  /** How much position and rotation vary, 0 (centred, upright) to 1 (default 0.3). */
  jitter?: number
  /** Shape–colour pairs held out, 0 to 6 (default 2). */
  heldOut?: number
  include?: 'seen' | 'all'
}

export interface PairedShapes {
  /** Images `[n][3 m²]`, channel-major. */
  a: number[][]
  /** Captions `[n][9]`. */
  b: number[][]
  shape: number[]
  size: number[]
  colour: number[]
  /** Each row's combination (an index into the 24 prototypes). */
  combination: number[]
  /** 1 for rows of held-out combinations. */
  heldOut: number[]
  /** The 24 noiseless captions, one per combination. */
  prototypes: number[][]
  combinationNames: string[]
  /** [shape, size, colour] codes of each combination. */
  combinationCodes: number[][]
  heldOutCombinations: number[]
  heldNames: string[]
  imageSize: number
}

/** Whether a point (relative to the centre; the image spans [−1, 1]²) is inside the shape of radius r turned by θ. */
function inside(shape: number, x: number, y: number, r: number, theta: number): boolean {
  const [c, s] = [Math.cos(theta), Math.sin(theta)]
  const u = c * x + s * y
  const v = -s * x + c * y
  switch (shape) {
    case 0:
      return x * x + y * y <= r * r
    case 1:
      return Math.max(Math.abs(u), Math.abs(v)) <= 0.78 * r
    case 2: {
      for (let k = 0; k < 3; k++) {
        const a = theta + Math.PI / 2 + (2 * Math.PI * k) / 3
        if (-(Math.cos(a) * x + Math.sin(a) * y) > r / 2) return false
      }
      return true
    }
    default: {
      const w = 0.3 * r
      return (Math.abs(u) <= w && Math.abs(v) <= r) || (Math.abs(v) <= w && Math.abs(u) <= r)
    }
  }
}

const COMBOS: number[][] = PAIRED_SHAPES.flatMap((_, sh) =>
  PAIRED_SIZES.flatMap((__, sz) => PAIRED_COLOURS.map((___, co) => [sh, sz, co])),
)

export function pairedShapes(seed: number, path: string, o: PairedShapesOptions): PairedShapes {
  const { n, size = 12, pixelNoise = 0.05, captionNoise = 0.15, jitter = 0.3, heldOut = 2, include = 'seen' } = o
  const held = HOLD_ORDER.slice(0, heldOut)
  const isHeld = (c: readonly number[]) => held.some(([sh, co]) => c[0] === sh && c[2] === co)
  const pool = COMBOS.map((_, k) => k).filter((k) => include === 'all' || !isHeld(COMBOS[k]))
  const C = PAIRED_COLOURS.length
  const dA = C * size * size
  const key = (part: string) => keyFromPath(seed, 'lab/paired-shapes', path, part)
  const u = toFlat(uniform(key('objects'), [n, 6]))
  const zPixel = toFlat(normal(key('pixels'), [n, dA]))
  const zCaption = toFlat(normal(key('captions'), [n, 9]))
  const sub = [-1 / 3, 0, 1 / 3]
  const px = 2 / size
  const out: PairedShapes = {
    a: [],
    b: [],
    shape: [],
    size: [],
    colour: [],
    combination: [],
    heldOut: [],
    prototypes: COMBOS.map(([sh, sz, co]) => {
      const p = new Array<number>(9).fill(0)
      p[sh] = 1
      p[4 + sz] = 1
      p[6 + co] = 1
      return p
    }),
    combinationNames: COMBOS.map(([sh, sz, co]) => `${PAIRED_SIZES[sz]} ${PAIRED_COLOURS[co]} ${PAIRED_SHAPES[sh]}`),
    combinationCodes: COMBOS,
    heldOutCombinations: COMBOS.flatMap((c, k) => (isHeld(c) ? [k] : [])),
    heldNames: held.map(([sh, co]) => `${PAIRED_COLOURS[co]} ${PAIRED_SHAPES[sh]}s`),
    imageSize: size,
  }
  for (let i = 0; i < n; i++) {
    const r = (j: number) => u[i * 6 + j]
    const k = pool[Math.min(pool.length - 1, Math.floor(r(0) * pool.length))]
    const [sh, sz, co] = COMBOS[k]
    const radius = sz === 0 ? 0.45 + 0.1 * r(1) : 0.75 + 0.15 * r(1)
    const room = jitter * Math.max(0, 0.95 - radius)
    const cx = room * (2 * r(2) - 1)
    const cy = room * (2 * r(3) - 1)
    const theta = jitter * Math.PI * (2 * r(4) - 1)
    const img = new Array<number>(dA)
    for (let row = 0; row < size; row++)
      for (let col = 0; col < size; col++) {
        const x0 = -1 + (col + 0.5) * px
        const y0 = 1 - (row + 0.5) * px
        let hits = 0
        for (const du of sub)
          for (const dv of sub) if (inside(sh, x0 + du * px - cx, y0 + dv * px - cy, radius, theta)) hits++
        for (let c = 0; c < C; c++) {
          const at = c * size * size + row * size + col
          img[at] = (PAIRED_RGB[co][c] * hits) / 9 + pixelNoise * zPixel[i * dA + at]
        }
      }
    const caption = out.prototypes[k].map((v, j) => v + captionNoise * zCaption[i * 9 + j])
    out.a.push(img)
    out.b.push(caption)
    out.shape.push(sh)
    out.size.push(sz)
    out.colour.push(co)
    out.combination.push(k)
    out.heldOut.push(isHeld(COMBOS[k]) ? 1 : 0)
  }
  return out
}
