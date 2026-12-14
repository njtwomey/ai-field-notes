import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { Backdrop, ResponsiveChart, useOverlay, useTokens } from 'omai-render/react'
import palette from '@design/palette.json'

const NO_PADDING = { top: 0, right: 0, bottom: 0, left: 0 }

/** A path in pixel coordinates (column, row with row 0 at the top), drawn over the image. */
export type PixelPath = { x: readonly number[]; y: readonly number[]; colour: string }

/** Presses on the image, reported as the pixel (column, row) under the pointer. */
function CellPicker({
  width,
  height,
  onCell,
}: {
  width: number
  height: number
  onCell: (c: number, r: number) => void
}) {
  const { dataOf } = useOverlay()
  return (
    <Backdrop
      cursor="pointer"
      onPointerDown={(e) => {
        const [x, y] = dataOf(e)
        const c = Math.round(x)
        const r = height - 1 - Math.round(y)
        if (c >= 0 && r >= 0 && c < width && r < height) onCell(c, r)
      }}
    />
  )
}

/**
 * A bare image of width × height pixels stored row by row with row 0 at the top, square pixels and no axes, in the
 * site's diverging ramp over [−1, 1] (red +1, blue −1) or its sequential ramp over a given range. Optional outlines
 * (an updated spin) and a press handler that reports the pixel.
 */
export function PixelImage({
  width,
  height,
  values,
  scale = 'diverging',
  range = [-1, 1],
  paths = [],
  onCell,
  extent = width,
  ariaLabel,
  className,
}: {
  width: number
  height: number
  values: ArrayLike<number>
  scale?: 'diverging' | 'sequential'
  range?: [number, number]
  paths?: readonly PixelPath[]
  onCell?: (c: number, r: number) => void
  /** Columns of space to reserve (at least `width`), so mosaics of different widths share one pixel size. */
  extent?: number
  ariaLabel: string
  className?: string
}) {
  const tk = useTokens()
  // heatmap rows run from the bottom, so the top image row goes last.
  const image = useMemo(() => {
    const rows = Array.from({ length: height }, (_, k) => {
      const r = height - 1 - k
      return Array.from({ length: width }, (_, c) => values[r * width + c])
    })
    const ramp =
      scale === 'diverging'
        ? [...palette.diverging.negative, palette.diverging.midpoint[tk.mode], ...palette.diverging.positive]
        : palette.sequential
    return heatmap(rows, {
      x: [0, width - 1],
      y: [0, height - 1],
      smooth: 'cells',
      ramp,
      range,
      ...(scale === 'diverging' ? { centre: 0 } : {}),
      colourBar: false,
    })
  }, [values, width, height, scale, range, tk.mode])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          image,
          ...(paths.length > 0
            ? [
                lines(
                  paths.map((p) => ({
                    x: [...p.x],
                    y: p.y.map((v) => height - 1 - v),
                    colour: p.colour,
                    width: 2,
                  })),
                ),
              ]
            : []),
        ],
        {
          // No axes are drawn, so the figure keeps no padding for them: the image fills the chart.
          figure: { ...fig, padding: NO_PADDING },
          aspect: 'equal',
          legend: false,
          tooltip: false,
          x: { show: false, splitLine: false, limits: [-0.5, Math.max(extent, width) - 0.5] },
          y: { show: false, splitLine: false, limits: [-0.5, height - 0.5] },
        },
      ),
    [image, paths, height, width, extent],
  )
  return (
    <div role="img" aria-label={ariaLabel} className={className}>
      <ResponsiveChart
        aspect={Math.max(extent, width) / height}
        build={build}
        overlay={onCell ? <CellPicker width={width} height={height} onCell={onCell} /> : undefined}
      />
    </div>
  )
}
