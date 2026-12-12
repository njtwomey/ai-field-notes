/**
 * The classical-vision specimens' scene: a rotated square, a disc and two one-pixel lines on a grey background, with
 * the clean image's true edges, the square's corners, the lines' normal-form parameters and the disc as truth. The noise
 * is drawn from omai-engine/random. omai-engine's `geometricScenes` draws polygons only (no lines or discs), so the
 * Hough figures need this one.
 */
import { keyFromPath, normal } from 'omai-engine/random'
import { fromStorage, toFlat, type Tensor } from 'omai-engine/tensor'

/** A line x cos θ + y sin θ = ρ (x the column, y the row), as Hough transforms parametrise it. */
export interface SceneLine {
  angle: number
  distance: number
}

export interface GeometricScene {
  /** The noisy image `[size, size]`, values near [0, 1]. */
  image: Tensor
  /** 1 where a pixel of the clean image differs from a 4-neighbour `[size, size]`. */
  edges: Float64Array
  corners: { row: number; col: number }[]
  lines: SceneLine[]
  circles: { row: number; col: number; radius: number }[]
}

/**
 * On a background of 0.2, a square of 0.85 rotated by `rotation` radians, a disc of 0.55 and two bright one-pixel
 * lines (1), plus Gaussian noise of standard deviation `noise`. The layout is drawn on a 96-pixel grid scaled to
 * `size`.
 */
export function geometricScene(seed: number, options: { size?: number; noise?: number; rotation?: number } = {}) {
  const { size = 96, noise = 0, rotation = 0.3 } = options
  const k = size / 96
  const sq = { row: 32 * k, col: 30 * k, half: 15 * k }
  const disc = { row: 66 * k, col: 64 * k, radius: 16 * k }
  // Each line passes through a chosen (row, col): ρ = col cos θ + row sin θ there.
  const lines: SceneLine[] = (
    [
      [-0.35, 78 * k, 14 * k],
      [1.25, 12 * k, 70 * k],
    ] as const
  ).map(([angle, row, col]) => ({ angle, distance: col * Math.cos(angle) + row * Math.sin(angle) }))
  const [c, s] = [Math.cos(rotation), Math.sin(rotation)]
  const clean = new Float64Array(size * size)
  for (let r = 0; r < size; r++)
    for (let x = 0; x < size; x++) {
      let v = 0.2
      const dr = r - sq.row
      const dc = x - sq.col
      if (Math.abs(c * dc + s * dr) <= sq.half && Math.abs(-s * dc + c * dr) <= sq.half) v = 0.85
      if ((r - disc.row) ** 2 + (x - disc.col) ** 2 <= disc.radius ** 2) v = 0.55
      for (const l of lines) if (Math.abs(x * Math.cos(l.angle) + r * Math.sin(l.angle) - l.distance) < 0.5) v = 1
      clean[r * size + x] = v
    }
  const edges = new Float64Array(size * size)
  for (let r = 0; r < size; r++)
    for (let x = 0; x < size; x++) {
      const v = clean[r * size + x]
      const differs = (
        [
          [r - 1, x],
          [r + 1, x],
          [r, x - 1],
          [r, x + 1],
        ] as const
      ).some(([a, b]) => a >= 0 && a < size && b >= 0 && b < size && clean[a * size + b] !== v)
      edges[r * size + x] = differs ? 1 : 0
    }
  const corners = (
    [
      [-1, -1],
      [1, -1],
      [1, 1],
      [-1, 1],
    ] as const
  ).map(([u, w]) => ({ col: sq.col + sq.half * (c * u - s * w), row: sq.row + sq.half * (s * u + c * w) }))
  const z = noise > 0 ? toFlat(normal(keyFromPath(seed, 'lab/vision-scene'), [size * size])) : null
  const pixels = z ? Float64Array.from(clean, (v, i) => v + noise * (z[i] ?? 0)) : clean
  return {
    image: fromStorage(pixels, [size, size], 'float64'),
    edges,
    corners,
    lines,
    circles: [disc],
  } satisfies GeometricScene
}

/** A flat disc footprint of radius r: the cells within r of the centre of a (2r + 1)-square. */
export function discFootprint(r: number): number[][] {
  return Array.from({ length: 2 * r + 1 }, (_, i) =>
    Array.from({ length: 2 * r + 1 }, (_, j) => ((i - r) ** 2 + (j - r) ** 2 <= r * r ? 1 : 0)),
  )
}
