/**
 * Drawing helpers for the grid figures of this chapter (images, token grids, kernels, masks) on omai-render charts. A
 * grid is stored top row first, as an image; heatmap rows run bottom up, so the grid is drawn with row r at chart
 * y = n − 1 − r and the y axis labelled with the row counted from the top.
 */
import palette from '@design/palette.json'
import type { AxisSpec } from 'omai-render/charts'
import { formatNumber, type ColourMode } from 'omai-render/theme'

/** A grid stored top row first, in the order `heatmap` reads rows (row 0 at the bottom). */
export const topRowFirst = (rows: readonly (readonly number[])[]): number[][] => [...rows].reverse().map((r) => [...r])

/** The chart y of row r of an n-row grid drawn with row 0 at the top. */
export const rowY = (r: number, n: number): number => n - 1 - r

/** The grid row (0 at the top) of chart y in an n-row grid. */
export const yRow = (y: number, n: number): number => n - 1 - y

/** The y axis of an n-row grid drawn with row 0 at the top: limits at the cell edges, ticks counted from the top. */
export function rowAxis(label: string, n: number, extra: Partial<AxisSpec> = {}): AxisSpec {
  return {
    label,
    limits: [-0.5, n - 0.5],
    format: (v) => {
      const r = n - 1 - v
      return Math.abs(r - Math.round(r)) > 1e-9 ? '' : formatNumber(Math.round(r))
    },
    ...extra,
  }
}

/** The x axis of an n-column grid: limits at the cell edges. */
export const columnAxis = (label: string, n: number, extra: Partial<AxisSpec> = {}): AxisSpec => ({
  label,
  limits: [-0.5, n - 0.5],
  ...extra,
})

/** The cell edges of a rows × cols grid as one NaN-separated polyline. */
export function cellEdges(rows: number, cols: number): { x: number[]; y: number[] } {
  const x: number[] = []
  const y: number[] = []
  for (let c = 0; c <= cols; c++) (x.push(c - 0.5, c - 0.5, Number.NaN), y.push(-0.5, rows - 0.5, Number.NaN))
  for (let r = 0; r <= rows; r++) (x.push(-0.5, cols - 0.5, Number.NaN), y.push(r - 0.5, r - 0.5, Number.NaN))
  return { x, y }
}

/** The site's sequential ramp. */
export const SEQUENTIAL: readonly string[] = palette.sequential

/** The pale neutral of the site palette (the diverging midpoint), for cells that are off. */
export const faintCell = (mode: ColourMode): string => palette.diverging.midpoint[mode]

/** Integer cell coordinates 0 … n − 1. */
export const cellsOf = (n: number): number[] => Array.from({ length: n }, (_, i) => i)
