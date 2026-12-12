/**
 * The augmentation gallery of the image-augmentation note: one source image of two shapes with their bounding boxes and
 * segmentation mask (engine `shapes`, painted in colour), and copies of it under one augmentation drawn afresh for each
 * copy. Flips, padded crops and cutout are the engine's modifiers (`withRandomFlip`, `withRandomCrop`, `withCutout`),
 * which move boxes and masks with the pixels. Random resized crops, random rotations, colour jitter and RandAugment are
 * stand-ins for missing engine modifiers (see OMAI_ENGINE_GAPS.md): each geometric one is an affine warp by the engine's
 * `image.affineTransform` (bilinear for pixels, nearest for the mask, zeros outside) with the box corners mapped by the
 * same affine map, and each photometric one is composed from `rgbToHsv`, `hsvToRgb`, `rgbToGrey`, `equalizeHist` and
 * `image.gaussianFilter`. RandAugment uses the paper's 14 operations on AutoAugment's scale, where M = 10 is the largest
 * setting of each operation and larger M extrapolates (clipped where a parameter leaves its range).
 */
import {
  asGenerated,
  generate,
  images,
  withCutout,
  withRandomCrop,
  withRandomFlip,
  type Generated,
  type ImageData,
} from 'omai-engine/data'
import { shapes } from 'omai-engine/datasets'
import { foldIn, keyFromPath, uniform, type Key } from 'omai-engine/random'
import { image } from 'omai-engine/signal'
import { fromStorage, toFlat, type Value } from 'omai-engine/tensor'
import { equalizeHist, hsvToRgb, rgbToGrey, rgbToHsv } from 'omai-engine/vision'

export type Operation = 'flip' | 'crop' | 'resized-crop' | 'rotation' | 'colour' | 'cutout' | 'randaugment'

export interface GalleryInput {
  readonly operation: Operation
  /** Padding of the padded crop in pixels. */
  readonly padding: number
  /** Smallest area fraction of the random resized crop. */
  readonly minScale: number
  /** Largest rotation in degrees. */
  readonly degrees: number
  /** Colour-jitter strength s in [0, 1]. */
  readonly strength: number
  /** Side of the cutout square in pixels. */
  readonly hole: number
  /** RandAugment: operations per image N and magnitude M (10 is AutoAugment's largest setting). */
  readonly count: number
  readonly magnitude: number
  readonly seed: number
}

export type Box = [number, number, number, number]

export interface Tile {
  /** RGB pixels, row 0 at the top. */
  readonly rgb: number[][][]
  /** Class of each pixel (0 background, 1 circle, 2 square, 3 triangle), row 0 at the top. */
  readonly mask: number[][]
  /** Boxes as [x0, y0, x1, y1] in pixels, y downwards. */
  readonly boxes: Box[]
  /** What was drawn for this copy. */
  readonly label: string
}

export const SIZE = 32
export const COPIES = 9
const AREA = SIZE * SIZE
/** Paint per mask class: background, circle, square, triangle. */
const PAINT: readonly (readonly [number, number, number])[] = [
  [0.94, 0.94, 0.92],
  [0.165, 0.471, 0.839],
  [0.922, 0.408, 0.204],
  [0.106, 0.686, 0.478],
]

/** Boxes [k, 4] as a list of [x0, y0, x1, y1]. */
function boxesOf(t: Value | undefined): Box[] {
  const flat = t ? toFlat(t) : []
  return Array.from({ length: flat.length / 4 }, (_, k) => flat.slice(4 * k, 4 * k + 4) as Box)
}

/** One image [SIZE, SIZE, 3] with its mask [SIZE, SIZE] and boxes, as plain arrays. */
interface Picture {
  readonly rgb: Float64Array
  readonly mask: Float64Array
  readonly boxes: Box[]
}

/** The source: two shapes from the engine's generator, painted by class. */
function source(): Picture {
  const made = generate(shapes, {
    knobs: { n: 1, size: SIZE, perImage: 2, noise: 0 },
    key: keyFromPath(0, 5600, 3),
  }).data
  const mask = Float64Array.from(made.masks ? toFlat(made.masks) : new Array<number>(AREA).fill(0))
  const rgb = new Float64Array(AREA * 3)
  mask.forEach((c, p) => rgb.set(PAINT[c] ?? [0, 0, 0], 3 * p))
  return { rgb, mask, boxes: boxesOf(made.boxes?.[0]) }
}

function replicate(one: Picture, n: number): Picture[] {
  return Array.from({ length: n }, () => ({
    rgb: Float64Array.from(one.rgb),
    mask: Float64Array.from(one.mask),
    boxes: one.boxes.map((b) => [...b] as Box),
  }))
}

/** The batch as an engine image dataset, for the engine's modifiers. */
function toGenerated(batch: Picture[]): Generated {
  const n = batch.length
  const pixels = new Float64Array(n * AREA * 3)
  batch.forEach((p, i) => pixels.set(p.rgb, i * AREA * 3))
  const masks = new Int32Array(n * AREA)
  batch.forEach((p, i) => masks.set(Int32Array.from(p.mask, Math.round), i * AREA))
  return asGenerated(
    images(fromStorage(pixels, [n, SIZE, SIZE, 3], 'float64'), {
      boxes: batch.map((p) => fromStorage(Float64Array.from(p.boxes.flat()), [p.boxes.length, 4], 'float64')),
      boxLabels: batch.map((p) => fromStorage(new Int32Array(p.boxes.length), [p.boxes.length], 'int32')),
      masks: fromStorage(masks, [n, SIZE, SIZE], 'int32'),
    }),
  )
}

function fromGenerated(g: Generated<ImageData>): Picture[] {
  const d = g.data
  const pixels = toFlat(d.images)
  const masks = d.masks ? toFlat(d.masks) : []
  const n = pixels.length / (AREA * 3)
  return Array.from({ length: n }, (_, i) => ({
    rgb: Float64Array.from(pixels.slice(i * AREA * 3, (i + 1) * AREA * 3)),
    mask: Float64Array.from(masks.slice(i * AREA, (i + 1) * AREA)),
    boxes: boxesOf(d.boxes?.[i]),
  }))
}

/** A forward affine map of continuous pixel coordinates (x right, y down): p' = A p + t, A = [[a, b], [c, d]]. */
interface Affine {
  readonly a: number
  readonly b: number
  readonly c: number
  readonly d: number
  readonly tx: number
  readonly ty: number
}

const about = (a: number, b: number, c: number, d: number): Affine => {
  // The same linear map about the image centre.
  const h = SIZE / 2
  return { a, b, c, d, tx: h - a * h - b * h, ty: h - c * h - d * h }
}

/**
 * Warp one image, its mask and its boxes by a forward affine map, with the engine's `image.affineTransform` (which
 * takes the output-to-input map in row, column order). Boxes become the tightest box around their mapped corners,
 * clipped to the image; boxes left without area are dropped.
 */
function warp({ rgb, mask, boxes }: Picture, f: Affine): Picture {
  const det = f.a * f.d - f.b * f.c
  const ia = f.d / det
  const ib = -f.b / det
  const ic = -f.c / det
  const id = f.a / det
  const ie = -(ia * f.tx + ib * f.ty)
  const iff = -(ic * f.tx + id * f.ty)
  // Pixel (row r, column c) has its centre at (c + 1/2, r + 1/2).
  const rowOffset = ic * 0.5 + id * 0.5 + iff - 0.5
  const colOffset = ia * 0.5 + ib * 0.5 + ie - 0.5
  const pixels = image.affineTransform(
    fromStorage(rgb, [SIZE, SIZE, 3], 'float64'),
    [
      [id, ic, 0],
      [ib, ia, 0],
      [0, 0, 1],
    ],
    { offset: [rowOffset, colOffset, 0], order: 1 },
  )
  const labels = image.affineTransform(
    fromStorage(mask, [SIZE, SIZE], 'float64'),
    [
      [id, ic],
      [ib, ia],
    ],
    { offset: [rowOffset, colOffset], order: 0 },
  )
  const moved = boxes.flatMap((bx): Box[] => {
    const corners = [
      [bx[0], bx[1]],
      [bx[2], bx[1]],
      [bx[0], bx[3]],
      [bx[2], bx[3]],
    ].map(([x = 0, y = 0]) => [f.a * x + f.b * y + f.tx, f.c * x + f.d * y + f.ty] as const)
    const xs = corners.map((p) => p[0])
    const ys = corners.map((p) => p[1])
    const clip = (v: number) => Math.min(SIZE, Math.max(0, v))
    const out: Box = [clip(Math.min(...xs)), clip(Math.min(...ys)), clip(Math.max(...xs)), clip(Math.max(...ys))]
    return out[2] - out[0] > 0.5 && out[3] - out[1] > 0.5 ? [out] : []
  })
  return {
    rgb: Float64Array.from(toFlat(pixels), (v) => Math.min(1, Math.max(0, Number(v)))),
    mask: Float64Array.from(toFlat(labels), Number),
    boxes: moved,
  }
}

const rotation = (deg: number): Affine => {
  // Positive angles turn the picture anticlockwise on screen (y points down).
  const t = (deg * Math.PI) / 180
  return about(Math.cos(t), Math.sin(t), -Math.sin(t), Math.cos(t))
}

/** Random resized crop (torchvision's rule): area fraction in [minScale, 1], aspect ratio log-uniform in [3/4, 4/3]. */
function resizedCrop(minScale: number, key: Key): { f: Affine; label: string } {
  const u = Array.from(uniform(key, [40]).data, Number)
  for (let k = 0; k < 10; k++) {
    const scale = minScale + (1 - minScale) * (u[4 * k] ?? 0)
    const ratio = Math.exp(Math.log(3 / 4) + (Math.log(4 / 3) - Math.log(3 / 4)) * (u[4 * k + 1] ?? 0))
    const w = Math.round(SIZE * Math.sqrt(scale * ratio))
    const h = Math.round(SIZE * Math.sqrt(scale / ratio))
    if (w < 1 || h < 1 || w > SIZE || h > SIZE) continue
    const x0 = Math.floor((u[4 * k + 2] ?? 0) * (SIZE - w + 1))
    const y0 = Math.floor((u[4 * k + 3] ?? 0) * (SIZE - h + 1))
    const sx = SIZE / w
    const sy = SIZE / h
    return { f: { a: sx, b: 0, c: 0, d: sy, tx: -sx * x0, ty: -sy * y0 }, label: `${w}×${h} at (${x0}, ${y0})` }
  }
  return { f: about(1, 0, 0, 1), label: 'whole image' }
}

/** One RGB image as [SIZE, SIZE, 3] rows. */
const asImage = (rgb: Float64Array) => fromStorage(rgb, [SIZE, SIZE, 3], 'float64')
const clip01 = (v: number) => Math.min(1, Math.max(0, v))

/** Blend an image with another: out = other + factor (x − other), clipped (PIL's ImageEnhance rule). */
function blend(rgb: Float64Array, other: ArrayLike<number>, factor: number): Float64Array {
  return Float64Array.from(rgb, (v, i) => clip01((other[i] ?? 0) + factor * (v - (other[i] ?? 0))))
}

/** Grey of each pixel repeated over the three channels. */
function greyRgb(rgb: Float64Array): Float64Array {
  const grey = Array.from(toFlat(rgbToGrey(asImage(rgb))), Number)
  return Float64Array.from({ length: AREA * 3 }, (_, i) => grey[Math.floor(i / 3)] ?? 0)
}

const brightness = (rgb: Float64Array, f: number) => blend(rgb, new Float64Array(rgb.length), f)
const saturation = (rgb: Float64Array, f: number) => blend(rgb, greyRgb(rgb), f)
function contrast(rgb: Float64Array, f: number) {
  const grey = greyRgb(rgb)
  const mean = grey.reduce((s, v) => s + v, 0) / grey.length
  return blend(rgb, new Float64Array(rgb.length).fill(mean), f)
}
function hueShift(rgb: Float64Array, turn: number) {
  const hsv = Float64Array.from(toFlat(rgbToHsv(asImage(rgb))), Number)
  for (let p = 0; p < AREA; p++) hsv[3 * p] = ((((hsv[3 * p] ?? 0) + 360 * turn) % 360) + 360) % 360
  return Float64Array.from(toFlat(hsvToRgb(fromStorage(hsv, [SIZE, SIZE, 3], 'float64'))), (v) => clip01(Number(v)))
}

/** Colour jitter at strength s (SimCLR's scale): factors in [1 − 0.8 s, 1 + 0.8 s], hue turned by up to 0.2 s. */
function colourJitter(rgb: Float64Array, s: number, key: Key) {
  const u = Array.from(uniform(key, [4], { low: -1, high: 1 }).data, Number)
  const [b, c, sat] = [0, 1, 2].map((k) => 1 + 0.8 * s * (u[k] ?? 0)) as [number, number, number]
  const h = 0.2 * s * (u[3] ?? 0)
  const out = hueShift(saturation(contrast(brightness(rgb, b), c), sat), h)
  return { rgb: out, label: `×${b.toFixed(2)}, hue ${h >= 0 ? '+' : '−'}${Math.abs(360 * h).toFixed(0)}°` }
}

/** Per-channel helpers for RandAugment. */
function perChannel(rgb: Float64Array, fn: (channel: number[][]) => ArrayLike<number>): Float64Array {
  const out = new Float64Array(rgb.length)
  for (let ch = 0; ch < 3; ch++) {
    const plane = Array.from({ length: SIZE }, (_, r) =>
      Array.from({ length: SIZE }, (_, c) => rgb[3 * (r * SIZE + c) + ch] ?? 0),
    )
    const done = fn(plane)
    for (let p = 0; p < AREA; p++) out[3 * p + ch] = clip01(Number(done[p] ?? 0))
  }
  return out
}
function autoContrast(rgb: Float64Array) {
  return perChannel(rgb, (plane) => {
    const flat = plane.flat()
    const lo = Math.min(...flat)
    const hi = Math.max(...flat)
    return hi > lo ? flat.map((v) => (v - lo) / (hi - lo)) : flat
  })
}
const equalise = (rgb: Float64Array) => perChannel(rgb, (plane) => Array.from(toFlat(equalizeHist(plane)), Number))
function sharpness(rgb: Float64Array, f: number) {
  const smooth = perChannel(rgb, (plane) => Array.from(toFlat(image.gaussianFilter(plane, 1)), Number))
  return blend(rgb, smooth, f)
}
const posterise = (rgb: Float64Array, bits: number) =>
  Float64Array.from(rgb, (v) => (Math.floor(Math.round(255 * v) / 2 ** (8 - bits)) * 2 ** (8 - bits)) / 255)
const solarise = (rgb: Float64Array, threshold: number) => Float64Array.from(rgb, (v) => (v >= threshold ? 1 - v : v))

/** RandAugment's 14 operations (Cubuk et al. 2020), each picked with probability 1/14. */
export const RANDAUGMENT_OPERATIONS = [
  'identity',
  'shear-x',
  'shear-y',
  'translate-x',
  'translate-y',
  'rotate',
  'brightness',
  'colour',
  'contrast',
  'sharpness',
  'posterise',
  'solarise',
  'autocontrast',
  'equalise',
] as const

function randAugment(one: Picture, n: number, m: number, key: Key) {
  const u = Array.from(uniform(key, [2 * n]).data, Number)
  let cur = one
  const names: string[] = []
  // AutoAugment's ranges at M = 10: 30°, shear 0.3, translation 150/331 of the side, factors 1 ± 0.9, 4 bits.
  const level = m / 10
  for (let k = 0; k < n; k++) {
    const op = RANDAUGMENT_OPERATIONS[Math.floor((u[2 * k] ?? 0) * RANDAUGMENT_OPERATIONS.length)] ?? 'identity'
    const sign = (u[2 * k + 1] ?? 0) < 0.5 ? -1 : 1
    names.push(op)
    const geometric = (f: Affine) => (cur = warp(cur, f))
    const photometric = (rgb: Float64Array) => (cur = { ...cur, rgb })
    if (op === 'shear-x') geometric(about(1, sign * 0.3 * level, 0, 1))
    else if (op === 'shear-y') geometric(about(1, 0, sign * 0.3 * level, 1))
    else if (op === 'translate-x') geometric({ a: 1, b: 0, c: 0, d: 1, tx: sign * (150 / 331) * SIZE * level, ty: 0 })
    else if (op === 'translate-y') geometric({ a: 1, b: 0, c: 0, d: 1, tx: 0, ty: sign * (150 / 331) * SIZE * level })
    else if (op === 'rotate') geometric(rotation(sign * 30 * level))
    else if (op === 'brightness') photometric(brightness(cur.rgb, Math.max(0, 1 + sign * 0.9 * level)))
    else if (op === 'colour') photometric(saturation(cur.rgb, Math.max(0, 1 + sign * 0.9 * level)))
    else if (op === 'contrast') photometric(contrast(cur.rgb, Math.max(0, 1 + sign * 0.9 * level)))
    else if (op === 'sharpness') photometric(sharpness(cur.rgb, Math.max(0, 1 + sign * 0.9 * level)))
    else if (op === 'posterise') photometric(posterise(cur.rgb, Math.max(1, 8 - Math.round(4 * level))))
    else if (op === 'solarise') photometric(solarise(cur.rgb, Math.max(0, 1 - level)))
    else if (op === 'autocontrast') photometric(autoContrast(cur.rgb))
    else if (op === 'equalise') photometric(equalise(cur.rgb))
  }
  return { ...cur, label: names.join(', ') }
}

function toTile({ rgb, mask, boxes }: Picture, label: string): Tile {
  return {
    rgb: Array.from({ length: SIZE }, (_, r) =>
      Array.from({ length: SIZE }, (_, c) => [0, 1, 2].map((ch) => rgb[3 * (r * SIZE + c) + ch] ?? 0)),
    ),
    mask: Array.from({ length: SIZE }, (_, r) => Array.from(mask.slice(r * SIZE, (r + 1) * SIZE), Math.round)),
    boxes,
    label,
  }
}

/** The source tile followed by COPIES augmented copies. */
export function gallery(input: GalleryInput): Tile[] {
  const one = source()
  const batch = replicate(one, COPIES)
  const key = keyFromPath(0, 5601, Math.max(0, Math.round(input.seed)))
  const first = toTile(one, 'source')
  const op = input.operation
  if (op === 'flip' || op === 'crop' || op === 'cutout') {
    const g = toGenerated(batch)
    const made =
      op === 'flip'
        ? withRandomFlip(g, { horizontal: 0.5, key })
        : op === 'crop'
          ? withRandomCrop(g, { padding: Math.max(0, Math.round(input.padding)), key })
          : withCutout(g, { size: Math.max(1, Math.round(input.hole)), fill: 0.5, key })
    const latents = made.truth.latents ?? {}
    const draws = (name: string) => {
      const v = latents[name]
      return v ? toFlat(v as Value) : []
    }
    const flips = draws('flippedHorizontal')
    const offsets = draws('cropOffsets')
    const label = (i: number) =>
      op === 'flip'
        ? flips[i]
          ? 'flipped'
          : 'not flipped'
        : op === 'crop'
          ? `shift (${-(offsets[2 * i + 1] ?? 0)}, ${-(offsets[2 * i] ?? 0)})`
          : 'hole'
    return [first, ...fromGenerated(made).map((picture, i) => toTile(picture, label(i)))]
  }
  const copies = batch.map((picture, i) => {
    const k = foldIn(key, i)
    if (op === 'resized-crop') {
      const { f, label } = resizedCrop(Math.min(1, Math.max(0.01, input.minScale)), k)
      return toTile(warp(picture, f), label)
    }
    if (op === 'rotation') {
      const angle = Math.round((Number(uniform(k, [1]).data[0]) * 2 - 1) * input.degrees)
      return toTile(warp(picture, rotation(angle)), `${angle}°`)
    }
    if (op === 'colour') {
      const j = colourJitter(picture.rgb, Math.min(1, Math.max(0, input.strength)), k)
      return toTile({ ...picture, rgb: j.rgb }, j.label)
    }
    const r = randAugment(picture, Math.max(1, Math.round(input.count)), Math.min(30, Math.max(0, input.magnitude)), k)
    return toTile(r, r.label)
  })
  return [first, ...copies]
}
