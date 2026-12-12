/**
 * A patch memory bank on toy texture images, in the manner of PatchCore (Roth et al. 2022). Features are raw p × p
 * pixel neighbourhoods rather than pretrained network activations; the bank, the nearest-neighbour score (omai
 * `kNearest`), the maximum over patches and the greedy coreset (omai `kCenterGreedy`, in the figure) are the same.
 */
import { kNearest } from 'omai-engine/numerics/spatial'
import { toArray } from 'omai-engine/tensor'
import type { Rand } from './deepOneClass'

export const SIZE = 28
export const PATCH = 5
const HALF = (PATCH - 1) / 2
/** Patch centres along each axis: HALF … SIZE − 1 − HALF. */
export const CENTRES = Array.from({ length: SIZE - 2 * HALF }, (_, i) => i + HALF)

export type Img = Float64Array // SIZE × SIZE, row-major
export type Spot = [number, number] // (column, row) in pixels

const ANGLE = Math.PI / 6
const PERIOD = 6

const bump = (col: number, row: number, at: Spot) => 0.8 * Math.exp(-((col - at[0]) ** 2 + (row - at[1]) ** 2) / 2)

/** Diagonal stripes of random phase with pixel noise, a bright rivet (normal) and optionally a dark dent (defect). */
export function texture(phase: number, rivet: Spot, dent: Spot | null, r: Rand): Img {
  const img = new Float64Array(SIZE * SIZE)
  for (let row = 0; row < SIZE; row++)
    for (let col = 0; col < SIZE; col++) {
      const t = (col * Math.cos(ANGLE) + row * Math.sin(ANGLE)) / PERIOD
      let v = 0.5 + 0.35 * Math.sin(2 * Math.PI * t + phase) + 0.04 * r.normal() + bump(col, row, rivet)
      if (dent) v -= bump(col, row, dent)
      img[row * SIZE + col] = v
    }
  return img
}

/** Every PATCH × PATCH neighbourhood as a row of PATCH² pixels, in the order of CENTRES (rows outer). */
export function patches(img: Img): number[][] {
  const out: number[][] = []
  for (const row of CENTRES)
    for (const col of CENTRES) {
      const f: number[] = []
      for (let dr = -HALF; dr <= HALF; dr++)
        for (let dc = -HALF; dc <= HALF; dc++) f.push(img[(row + dr) * SIZE + col + dc])
      out.push(f)
    }
  return out
}

/** Distance from each test patch to its nearest memory patch (omai `kNearest`), as a grid over CENTRES (rows outer). */
export function anomalyMap(img: Img, memory: number[][]): number[][] {
  const near = toArray(kNearest(memory, patches(img), 1).distances) as number[][]
  const n = CENTRES.length
  return CENTRES.map((_, i) => CENTRES.map((_, j) => near[i * n + j][0]))
}
