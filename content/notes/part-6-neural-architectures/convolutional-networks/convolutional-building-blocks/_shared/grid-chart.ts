/**
 * Drawing helpers for the grid figures of this chapter (images, kernels, channel matrices) on omai-render charts. A grid
 * is stored top row first, as an image; heatmap rows run bottom up, so the grid is drawn with row r at chart y = n − 1 − r
 * and the y axis labelled with the row number counted from the top.
 */
import palette from '@design/palette.json'
import type { AxisSpec } from 'omai-render/charts'
import type { ColourMode } from 'omai-render/theme'
import { formatNumber } from 'omai-render/theme'

/** A grid stored top row first, in the order `heatmap` reads rows (row 0 at the bottom). */
export const topRowFirst = (rows: readonly (readonly number[])[]): number[][] => [...rows].reverse().map((r) => [...r])

/** The chart y of row r of an n-row grid drawn with row 0 at the top. */
export const rowY = (r: number, n: number): number => n - 1 - r

/** The grid row (0 at the top) of chart y in an n-row grid. */
export const yRow = (y: number, n: number): number => n - 1 - y

/**
 * The y axis of an n-row grid drawn with row 0 at the top: limits at the cell edges, ticks labelled with the row
 * counted from the top (or by `format` of that row).
 */
export function rowAxis(label: string, n: number, format?: (row: number) => string): AxisSpec {
  return {
    label,
    limits: [-0.5, n - 0.5],
    format: (v) => {
      const r = n - 1 - v
      if (Math.abs(r - Math.round(r)) > 1e-9) return ''
      return format ? format(Math.round(r)) : formatNumber(Math.round(r))
    },
  }
}

/** The x axis of an n-column grid: limits at the cell edges. */
export const columnAxis = (label: string, n: number, extra: Partial<AxisSpec> = {}): AxisSpec => ({
  label,
  limits: [-0.5, n - 0.5],
  ...extra,
})

/** Cell edges of a grid as one NaN-separated polyline: vertical lines at `xs` over `yRange`, horizontal at `ys`. */
export function gridEdges(
  xs: readonly number[],
  ys: readonly number[],
  xRange: readonly [number, number],
  yRange: readonly [number, number],
): { x: number[]; y: number[] } {
  const x: number[] = []
  const y: number[] = []
  for (const v of xs) (x.push(v, v, Number.NaN), y.push(yRange[0], yRange[1], Number.NaN))
  for (const v of ys) (x.push(xRange[0], xRange[1], Number.NaN), y.push(v, v, Number.NaN))
  return { x, y }
}

/** The site's sequential ramp. */
export const SEQUENTIAL: readonly string[] = palette.sequential

/** The site's diverging ramp in a colour mode. */
export const divergingRamp = (mode: ColourMode): string[] => [
  ...palette.diverging.negative,
  palette.diverging.midpoint[mode],
  ...palette.diverging.positive,
]
