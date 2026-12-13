/**
 * The pictures of the image-preprocessing note, on real pixels.
 *
 * - `fitToShape`: a 16:9 scene brought to a target aspect ratio and size by squishing (the engine's `resize`, bilinear
 *   with Gaussian anti-aliasing), centre cropping (the engine's `slice`, then `resize`) and letterboxing (`resize`, then
 *   the engine's `pad` with mid grey).
 * - `downsample`: a zone plate shrunk by an integer factor k with nearest-neighbour sampling, bilinear interpolation
 *   without anti-aliasing (both the engine's `resize` with `antiAliasing: false`), Gaussian anti-aliasing then bilinear
 *   (`resize` with its default filter) and area averaging (a stand-in composed from `reshape` and `mean`; see
 *   OMAI_ENGINE_GAPS.md), with measures of the moiré each leaves.
 * - `tiling`: a large synthetic tissue image (smoothed seeded noise and Poisson-disk cells drawn with the engine's
 *   `fillPoly`) cut into square tiles of size p with overlap o; the tile grid is a stand-in for a missing engine method.
 *
 * Images are RGB or grey values in [0, 1], row 0 at the top, stored row by row (RGB interleaved).
 */
import { gaussianFilter, resize } from 'omai-engine/signal/image'
import { keyFromPath, normal, poissonDisk, uniform } from 'omai-engine/random'
import { fromStorage, mean, pad, reshape, slice, toFlat, type Tensor } from 'omai-engine/tensor'
import { ellipsePoints, fillPoly } from 'omai-engine/vision'

/** An image: `data` holds `width · height · channels` values in [0, 1], row 0 at the top. */
export interface Picture {
  readonly width: number
  readonly height: number
  readonly channels: 1 | 3
  readonly data: Float64Array
}

type Rgb = readonly [number, number, number]

const tensorOf = (p: Picture) =>
  fromStorage(p.data, p.channels === 3 ? [p.height, p.width, 3] : [p.height, p.width], 'float64')

function pictureOf(t: Parameters<typeof toFlat>[0], width: number, height: number, channels: 1 | 3): Picture {
  return { width, height, channels, data: Float64Array.from(toFlat(t)) }
}

/** Resize with the engine's bilinear interpolation and its Gaussian anti-aliasing when shrinking. */
function resized(p: Picture, width: number, height: number): Picture {
  const shape = p.channels === 3 ? [height, width, 3] : [height, width]
  return pictureOf(resize(tensorOf(p), shape), width, height, p.channels)
}

// ---------------------------------------------------------------------------------------------------------------
// 1. Fitting an image to a target shape
// ---------------------------------------------------------------------------------------------------------------

export const SCENE_W = 192
export const SCENE_H = 108
/** The letterbox fill (mid grey). */
export const PAD_GREY = 0.5

/** Circles of the scene, centre (x, y) and radius in source pixels, for the caption and the probes. */
export const SCENE_CIRCLES = {
  sun: { x: 150, y: 24, r: 13 },
  ball: { x: 16, y: 88, r: 10 },
  wheelBack: { x: 170, y: 95, r: 7 },
} as const

let sceneCache: Picture | undefined

/**
 * A 16:9 landscape of 192 × 108 pixels: sky over a horizon, a sun, a house in the middle, a tree, a ball at the left
 * edge and a cart at the right edge (so a centre crop to a square cuts both), with seeded speckle in the grass.
 */
export function scene(): Picture {
  if (sceneCache) return sceneCache
  const W = SCENE_W
  const H = SCENE_H
  const horizon = 70
  const data = new Float64Array(W * H * 3)
  const speckle = toFlat(normal(keyFromPath(0, 7100, 1), [H * W], { scale: 0.035 }))
  const sky0: Rgb = [0.55, 0.74, 0.93]
  const sky1: Rgb = [0.86, 0.92, 0.98]
  const grass: Rgb = [0.38, 0.62, 0.3]
  for (let r = 0; r < H; r++)
    for (let c = 0; c < W; c++) {
      const i = 3 * (r * W + c)
      if (r < horizon) {
        const t = r / horizon
        for (let k = 0; k < 3; k++) data[i + k] = sky0[k] + t * (sky1[k] - sky0[k])
      } else {
        const n = speckle[r * W + c]
        for (let k = 0; k < 3; k++)
          data[i + k] = Math.min(1, Math.max(0, grass[k] * (1 - (0.12 * (r - horizon)) / (H - horizon)) + n))
      }
    }
  let img: Tensor = fromStorage(data, [H, W, 3], 'float64')
  const disc = (x: number, y: number, r: number): [number, number][] => ellipsePoints([x, y], [r, r], 0, 0, 360, 3)
  const { sun, ball, wheelBack } = SCENE_CIRCLES
  img = fillPoly(img, [disc(sun.x, sun.y, sun.r)], [0.98, 0.8, 0.25])
  // Hills behind the horizon.
  img = fillPoly(
    img,
    [
      [
        [0, horizon],
        [30, 58],
        [62, 66],
        [100, 54],
        [140, 64],
        [191, 56],
        [191, horizon],
      ],
    ],
    [0.45, 0.6, 0.45],
  )
  // House: walls, roof, door and window.
  img = fillPoly(
    img,
    [
      [
        [76, 50],
        [116, 50],
        [116, 84],
        [76, 84],
      ],
    ],
    [0.93, 0.87, 0.75],
  )
  img = fillPoly(
    img,
    [
      [
        [70, 51],
        [96, 30],
        [122, 51],
      ],
    ],
    [0.72, 0.25, 0.2],
  )
  img = fillPoly(
    img,
    [
      [
        [91, 66],
        [101, 66],
        [101, 84],
        [91, 84],
      ],
    ],
    [0.42, 0.27, 0.16],
  )
  img = fillPoly(
    img,
    [
      [
        [104, 58],
        [112, 58],
        [112, 66],
        [104, 66],
      ],
      [
        [80, 58],
        [88, 58],
        [88, 66],
        [80, 66],
      ],
    ],
    [0.45, 0.62, 0.85],
  )
  // Tree: trunk and round crown.
  img = fillPoly(
    img,
    [
      [
        [48, 62],
        [53, 62],
        [53, 84],
        [48, 84],
      ],
    ],
    [0.4, 0.27, 0.15],
  )
  img = fillPoly(img, [disc(50, 52, 14)], [0.16, 0.45, 0.2])
  // Ball at the left edge, a cart with round wheels at the right edge.
  img = fillPoly(img, [disc(ball.x, ball.y, ball.r)], [0.86, 0.2, 0.22])
  img = fillPoly(
    img,
    [
      [
        [160, 74],
        [188, 74],
        [188, 90],
        [160, 90],
      ],
    ],
    [0.25, 0.35, 0.65],
  )
  img = fillPoly(img, [disc(wheelBack.x, wheelBack.y, wheelBack.r), disc(182, 95, 7)], [0.15, 0.15, 0.15])
  sceneCache = pictureOf(img, W, H, 3)
  return sceneCache
}

/** A box in pixels: columns [x0, x1) and rows [y0, y1), row 0 at the top. */
export interface PixelBox {
  readonly x0: number
  readonly y0: number
  readonly x1: number
  readonly y1: number
}

export interface Fitted {
  readonly width: number
  readonly height: number
  readonly squish: Picture
  readonly crop: Picture
  readonly letterbox: Picture
  /** The crop window on the source. */
  readonly window: PixelBox
  /** Which way the crop window can slide on the source. */
  readonly slack: 'x' | 'y' | 'none'
  /** The scaled image inside the letterbox output. */
  readonly content: PixelBox
  /** Ratio of the larger to the smaller of the squish's horizontal and vertical scale factors (1 means no distortion). */
  readonly distortion: number
  /** Which way squished circles are stretched relative to the other axis. */
  readonly elongated: 'tall' | 'wide' | 'none'
  /** Share of the source pixels outside the crop window. */
  readonly cropped: number
  /** Share of the letterbox output that is padding. */
  readonly padded: number
}

/** The output size for an aspect ratio (width / height) with the longer side `size`. */
export function targetSize(aspect: number, size: number): { width: number; height: number } {
  return aspect >= 1
    ? { width: size, height: Math.max(1, Math.round(size / aspect)) }
    : { width: Math.max(1, Math.round(size * aspect)), height: size }
}

/**
 * The scene brought to a target aspect ratio (width / height) and size (the longer side, in pixels) three ways.
 * `shift` in [-1, 1] slides the crop window from one end of its free axis to the other (0 is the centre crop).
 */
export function fitToShape(aspect: number, size: number, shift: number): Fitted {
  const src = scene()
  const W = src.width
  const H = src.height
  const { width, height } = targetSize(aspect, size)
  const outAspect = width / height

  // Squish: both axes resized independently.
  const squish = resized(src, width, height)
  const sx = width / W
  const sy = height / H
  const distortion = Math.max(sx / sy, sy / sx)
  const elongated = Math.abs(distortion - 1) < 1e-9 ? 'none' : sy > sx ? 'tall' : 'wide'

  // Crop: the largest window of the output's aspect ratio, slid along its free axis, then resized.
  const srcAspect = W / H
  let ww = W
  let wh = H
  if (outAspect < srcAspect) ww = Math.min(W, Math.max(1, Math.round(H * outAspect)))
  else wh = Math.min(H, Math.max(1, Math.round(W / outAspect)))
  const s = Math.min(1, Math.max(-1, shift))
  const x0 = Math.round(((1 + s) / 2) * (W - ww))
  const y0 = Math.round(((1 + s) / 2) * (H - wh))
  const window: PixelBox = { x0, y0, x1: x0 + ww, y1: y0 + wh }
  const slack = ww < W ? 'x' : wh < H ? 'y' : 'none'
  const cut = slice(tensorOf(src), [y0, x0, 0], [y0 + wh, x0 + ww, 3])
  const crop = resized(pictureOf(cut, ww, wh, 3), width, height)

  // Letterbox: one scale for both axes so the whole image fits, then mid-grey padding around it.
  const scale = Math.min(width / W, height / H)
  const cw = Math.min(width, Math.max(1, Math.round(W * scale)))
  const ch = Math.min(height, Math.max(1, Math.round(H * scale)))
  const left = Math.floor((width - cw) / 2)
  const top = Math.floor((height - ch) / 2)
  const inner = resized(src, cw, ch)
  const boxed = pad(
    tensorOf(inner),
    [
      [top, height - ch - top],
      [left, width - cw - left],
      [0, 0],
    ],
    PAD_GREY,
  )
  const letterbox = pictureOf(boxed, width, height, 3)

  return {
    width,
    height,
    squish,
    crop,
    letterbox,
    window,
    slack,
    content: { x0: left, y0: top, x1: left + cw, y1: top + ch },
    distortion,
    elongated,
    cropped: 1 - (ww * wh) / (W * H),
    padded: 1 - (cw * ch) / (width * height),
  }
}

// ---------------------------------------------------------------------------------------------------------------
// 2. Downsampling and aliasing
// ---------------------------------------------------------------------------------------------------------------

/** Side of the zone plate in pixels. */
export const ZONE_N = 192
/** Radius at which the zone plate's local frequency reaches 0.5 cycles per pixel (the source's Nyquist limit). */
export const ZONE_R = ZONE_N / Math.SQRT2
const ZONE_C = (ZONE_N - 1) / 2

/** The zone plate's value at (x, y) in pixels: 0.5 + 0.5 cos(π r² / (2R)), local frequency r / (2R) cycles per pixel. */
export const zoneValue = (x: number, y: number): number =>
  0.5 + 0.5 * Math.cos((Math.PI * ((x - ZONE_C) ** 2 + (y - ZONE_C) ** 2)) / (2 * ZONE_R))

let zoneCache: Picture | undefined

/** A zone plate of ZONE_N × ZONE_N pixels: rings whose frequency grows linearly from the centre to 0.5 at the corners. */
export function zonePlate(): Picture {
  if (zoneCache) return zoneCache
  const data = new Float64Array(ZONE_N * ZONE_N)
  for (let y = 0; y < ZONE_N; y++) for (let x = 0; x < ZONE_N; x++) data[y * ZONE_N + x] = zoneValue(x, y)
  zoneCache = { width: ZONE_N, height: ZONE_N, channels: 1, data }
  return zoneCache
}

export type Method = 'nearest' | 'bilinear' | 'gaussian' | 'area'

export const METHOD_LABELS: Record<Method, string> = {
  nearest: 'nearest neighbour',
  bilinear: 'bilinear, no anti-aliasing',
  gaussian: 'Gaussian blur, then bilinear',
  area: 'area averaging',
}

/**
 * Area averaging by an integer factor k (OpenCV's INTER_AREA, Pillow's box filter): each output pixel is the mean of a
 * k × k block. A stand-in composed from the engine's `reshape` and `mean` (see OMAI_ENGINE_GAPS.md).
 */
function areaAverage(p: Picture, k: number): Picture {
  const n = p.width / k
  const blocks = reshape(tensorOf(p), [n, k, n, k])
  return pictureOf(mean(blocks, [1, 3]), n, n, 1)
}

export interface Downsampled {
  /** The output, n × n pixels. */
  readonly image: Picture
  /**
   * Moiré: RMS deviation from mid grey of the output pixels outside the ring, where the source frequency exceeds the
   * output's Nyquist limit and an ideal low-pass result is flat grey, as a share of the zone plate's RMS contrast.
   */
  readonly moire: number
  /**
   * Detail kept: RMS deviation from mid grey of the output pixels inside the ring, where an ideal low-pass result keeps
   * the rings at full contrast, as a share of the zone plate's RMS contrast.
   */
  readonly kept: number
}

export interface Downsampling {
  /** Output side n = floor(N / k). */
  readonly n: number
  /** The source columns and rows used: [offset, offset + n k), centred. */
  readonly offset: number
  /** Radius (source pixels) inside which the zone plate's frequency is below the output's Nyquist limit 1 / (2k). */
  readonly ring: number
  readonly a: Downsampled
  readonly b: Downsampled
}

function measured(img: Picture, k: number, offset: number): Downsampled {
  const n = img.width
  const contrast = 0.5 / Math.SQRT2
  const sums = [0, 0]
  const counts = [0, 0]
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++) {
      const x = offset + (j + 0.5) * k - 0.5
      const y = offset + (i + 0.5) * k - 0.5
      const side = Math.hypot(x - ZONE_C, y - ZONE_C) < ZONE_R / k ? 0 : 1
      sums[side] += (img.data[i * n + j] - 0.5) ** 2
      counts[side]++
    }
  const rms = (side: number) => (counts[side] > 0 ? Math.sqrt(sums[side] / counts[side]) / contrast : 0)
  return { image: img, kept: rms(0), moire: rms(1) }
}

/** Shrink the zone plate by k with one method. */
function shrink(src: Picture, k: number, method: Method): Picture {
  const n = src.width / k
  if (method === 'area') return areaAverage(src, k)
  const t = resize(tensorOf(src), [n, n], {
    order: method === 'nearest' ? 0 : 1,
    antiAliasing: method === 'gaussian',
  })
  return pictureOf(t, n, n, 1)
}

/** The zone plate shrunk by an integer factor k with two methods, and the moiré each leaves. */
export function downsample(k: number, a: Method, b: Method): Downsampling {
  const full = zonePlate()
  const n = Math.floor(ZONE_N / k)
  const m = n * k
  const offset = Math.floor((ZONE_N - m) / 2)
  const src =
    m === ZONE_N ? full : pictureOf(slice(tensorOf(full), [offset, offset], [offset + m, offset + m]), m, m, 1)
  return {
    n,
    offset,
    ring: ZONE_R / k,
    a: measured(shrink(src, k, a), k, offset),
    b: measured(shrink(src, k, b), k, offset),
  }
}

// ---------------------------------------------------------------------------------------------------------------
// 3. Tiling a large image
// ---------------------------------------------------------------------------------------------------------------

export const TISSUE_W = 384
export const TISSUE_H = 256

/** A cell of the tissue image: centre and radius in pixels. */
export interface Cell {
  readonly x: number
  readonly y: number
  readonly r: number
}

/** Vertical half-axis of a cell over its horizontal half-axis. */
const CELL_SQUASH = 0.85

let tissueCache: { picture: Picture; cells: Cell[] } | undefined

/**
 * A stand-in for a whole-slide image: pink stroma (seeded noise smoothed by the engine's Gaussian filter) with purple
 * cells at Poisson-disk positions, each with a darker nucleus.
 */
export function tissue(): { picture: Picture; cells: Cell[] } {
  if (tissueCache) return tissueCache
  const W = TISSUE_W
  const H = TISSUE_H
  const noise = toFlat(gaussianFilter(normal(keyFromPath(0, 7100, 3), [H, W]), 5))
  let lo = Infinity
  let hi = -Infinity
  for (const v of noise) {
    lo = Math.min(lo, v)
    hi = Math.max(hi, v)
  }
  const pale: Rgb = [0.97, 0.88, 0.92]
  const deep: Rgb = [0.86, 0.6, 0.74]
  const data = new Float64Array(W * H * 3)
  for (let p = 0; p < W * H; p++) {
    const t = (noise[p] - lo) / (hi - lo)
    for (let c = 0; c < 3; c++) data[3 * p + c] = pale[c] + t * (deep[c] - pale[c])
  }
  const centres = toFlat(poissonDisk(keyFromPath(0, 7100, 4), 2, 30, { lower: [10, 10], upper: [W - 10, H - 10] }))
  const count = centres.length / 2
  const radii = toFlat(uniform(keyFromPath(0, 7100, 5), [count], { low: 6, high: 10 }))
  const cells: Cell[] = Array.from({ length: count }, (_, i) => ({
    x: centres[2 * i],
    y: centres[2 * i + 1],
    r: radii[i],
  }))
  let img: Tensor = fromStorage(data, [H, W, 3], 'float64')
  img = fillPoly(
    img,
    cells.map((c) => ellipsePoints([c.x, c.y], [c.r, CELL_SQUASH * c.r], 0, 0, 360, 5)),
    [0.62, 0.42, 0.72],
  )
  img = fillPoly(
    img,
    cells.map((c) => ellipsePoints([c.x + 1, c.y], [c.r * 0.45, c.r * 0.4], 0, 0, 360, 10)),
    [0.3, 0.16, 0.45],
  )
  tissueCache = { picture: pictureOf(img, W, H, 3), cells }
  return tissueCache
}

/** Tile starts along one axis of length L: stride p − o, as many as needed to reach the end, the last padded. */
export function tileStarts(length: number, p: number, o: number): number[] {
  const stride = p - o
  const n = length <= p ? 1 : Math.ceil((length - p) / stride) + 1
  return Array.from({ length: n }, (_, i) => i * stride)
}

export interface Tiling {
  readonly xs: number[]
  readonly ys: number[]
  readonly tiles: number
  /** Tiles at the same tile size with no overlap. */
  readonly tilesWithoutOverlap: number
  /** Coverage count of each pixel, row by row (1, 2 or 4 for overlap below half a tile). */
  readonly coverage: Uint8Array
  /** Share of the image's pixels covered by two or more tiles. */
  readonly redundant: number
  /** Pixels processed (tiles · p², padding included) over the pixels processed with no overlap, minus one. */
  readonly extra: number
  /** Share of the processed pixels that lie outside the image (padding). */
  readonly padding: number
  /** Indices of cells that no single tile contains whole. */
  readonly cut: number[]
}

/** Square tiles of side p with overlap o over the tissue image. */
export function tiling(p: number, o: number): Tiling {
  const { cells } = tissue()
  const W = TISSUE_W
  const H = TISSUE_H
  const xs = tileStarts(W, p, o)
  const ys = tileStarts(H, p, o)
  const along = (length: number, starts: number[]) => {
    const c = new Uint8Array(length)
    for (const s of starts) for (let i = s; i < Math.min(length, s + p); i++) c[i]++
    return c
  }
  const cx = along(W, xs)
  const cy = along(H, ys)
  const coverage = new Uint8Array(W * H)
  let once = 0
  for (let r = 0; r < H; r++)
    for (let c = 0; c < W; c++) {
      const v = cx[c] * cy[r]
      coverage[r * W + c] = v
      if (v === 1) once++
    }
  const tiles = xs.length * ys.length
  const inX = xs.reduce((a, s) => a + Math.min(W, s + p) - s, 0)
  const inY = ys.reduce((a, s) => a + Math.min(H, s + p) - s, 0)
  const inside = inX * inY
  const plain = tileStarts(W, p, 0).length * tileStarts(H, p, 0).length
  // A cell is whole in a tile when its pixel extent [centre − r, centre + r] lies inside the tile along both axes.
  const fits = (lo: number, hi: number, starts: number[]) => starts.some((s) => s <= lo && hi <= s + p)
  const cut: number[] = []
  cells.forEach((cell, i) => {
    const ry = CELL_SQUASH * cell.r
    if (!fits(cell.x - cell.r, cell.x + cell.r, xs) || !fits(cell.y - ry, cell.y + ry, ys)) cut.push(i)
  })
  return {
    xs,
    ys,
    tiles,
    tilesWithoutOverlap: plain,
    coverage,
    redundant: 1 - once / (W * H),
    extra: tiles / plain - 1,
    padding: 1 - inside / (tiles * p * p),
    cut,
  }
}
