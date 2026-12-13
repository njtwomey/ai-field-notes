/**
 * One image of the image-preprocessing figures on bare pixel axes, with outlines and marks over it and an optional
 * overlay of handles. The image sits in a frame of `frame` pixels (so panels of different image sizes line up), at
 * offset `at`; outlines and marks are given in the image's own pixel coordinates (x = column, y = row, row 0 at the
 * top), and `toChart` converts them for a handle.
 */
import { useCallback, useMemo, type ReactNode } from 'react'
import { cartesian, image, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { ResponsiveChart } from 'omai-render/react'
import type { Picture } from './preprocess'

/** A path in image pixel coordinates (y downwards). */
export interface Outline {
  readonly name: string
  readonly x: readonly number[]
  readonly y: readonly number[]
  readonly colour: string
  readonly width?: number
  readonly dashed?: boolean
}

/** Marks in image pixel coordinates (y downwards). */
export interface Marks {
  readonly name: string
  readonly x: readonly number[]
  readonly y: readonly number[]
  readonly colour: string
  readonly symbol?: 'diamond' | 'circle'
  readonly size?: number
}

/** RGBA bytes of a picture, each pixel repeated `repeat` times along both axes so it stays crisp when scaled. */
export function pixelsOf(
  p: Picture,
  repeat = 1,
  tint?: (index: number) => readonly [number, number, number, number] | undefined,
) {
  const w = p.width * repeat
  const h = p.height * repeat
  const rgba = new Uint8ClampedArray(w * h * 4)
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const s = Math.floor(y / repeat) * p.width + Math.floor(x / repeat)
      const o = 4 * (y * w + x)
      const extra = tint?.(s)
      for (let k = 0; k < 3; k++) {
        const v = p.channels === 3 ? p.data[3 * s + k] : p.data[s]
        const byte = 255 * Math.min(1, Math.max(0, v))
        rgba[o + k] = Math.round(extra ? byte + extra[3] * (extra[k] - byte) : byte)
      }
      rgba[o + 3] = 255
    }
  return { width: w, height: h, rgba }
}

/** The repeat that brings a picture's longer side to at least `target` pixels. */
export const repeatFor = (p: Picture, target = 256) => Math.max(1, Math.ceil(target / Math.max(p.width, p.height)))

/** A colour `#rrggbb` as bytes. */
export function rgbOf(hex: string): [number, number, number] {
  const m = /^#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})/i.exec(hex)
  return m ? [parseInt(m[1], 16), parseInt(m[2], 16), parseInt(m[3], 16)] : [128, 128, 128]
}

/** A closed rectangle path through the pixel edges of columns [x0, x1) and rows [y0, y1). */
export const rectPath = (x0: number, y0: number, x1: number, y1: number) => ({
  x: [x0, x1, x1, x0, x0],
  y: [y0, y0, y1, y1, y0],
})

export interface ImagePanelProps {
  readonly picture: Picture
  /** The frame [width, height] in pixels of this picture (default the picture). */
  readonly frame?: readonly [number, number]
  /** Top-left corner of the picture in the frame (default centred). */
  readonly at?: readonly [number, number]
  readonly tint?: (index: number) => readonly [number, number, number, number] | undefined
  readonly outlines?: readonly Outline[]
  readonly marks?: readonly Marks[]
  readonly overlay?: ReactNode
  readonly label: string
}

/** Chart coordinates of an image pixel position in a frame of height `frameH` with the image at `at`. */
export const chartOf = (frameH: number, at: readonly [number, number]) => (x: number, y: number) =>
  [at[0] + x, frameH - at[1] - y] as [number, number]

export function placement(picture: Picture, frame?: readonly [number, number], at?: readonly [number, number]) {
  const [fw, fh] = frame ?? [picture.width, picture.height]
  const corner: [number, number] = at ? [at[0], at[1]] : [(fw - picture.width) / 2, (fh - picture.height) / 2]
  return { fw, fh, corner, toChart: chartOf(fh, corner) }
}

export function ImagePanel({ picture, frame, at, tint, outlines, marks, overlay, label }: ImagePanelProps) {
  const { fw, fh, corner } = placement(picture, frame, at)
  const [cx, cy] = corner
  const base = useMemo(
    () =>
      image(pixelsOf(picture, repeatFor(picture), tint), {
        x: [cx, cx + picture.width],
        y: [fh - cy - picture.height, fh - cy],
      }),
    [picture, tint, fh, cx, cy],
  )
  const build = useCallback(
    (fig: Figure) => {
      const toChart = chartOf(fh, [cx, cy])
      const paths = (outlines ?? []).map((o) => {
        const pts = o.x.map((x, i) => toChart(x, o.y[i]))
        return {
          name: o.name,
          x: pts.map((p) => p[0]),
          y: pts.map((p) => p[1]),
          colour: o.colour,
          width: o.width ?? 1.5,
          ...(o.dashed ? { dash: 'dashed' as const } : {}),
        }
      })
      const dots = (marks ?? [])
        .filter((m) => m.x.length > 0)
        .map((m) => {
          const pts = m.x.map((x, i) => toChart(x, m.y[i]))
          return {
            name: m.name,
            x: pts.map((p) => p[0]),
            y: pts.map((p) => p[1]),
            colour: m.colour,
            symbol: m.symbol ?? 'diamond',
            size: m.size ?? 9,
          }
        })
      return cartesian(
        [base, ...(paths.length > 0 ? [lines(paths)] : []), ...(dots.length > 0 ? [points(dots)] : [])],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          tooltip: false,
          x: { show: false, splitLine: false, limits: [-0.5, fw + 0.5] },
          y: { show: false, splitLine: false, limits: [-0.5, fh + 0.5] },
        },
      )
    },
    [base, outlines, marks, fw, fh, cx, cy],
  )
  return <ResponsiveChart aspect={(fw + 1) / (fh + 1)} label={label} build={build} overlay={overlay} />
}

/** A titled panel. */
export function Panel({ title, children }: { title: ReactNode; children: ReactNode }) {
  return (
    <div className="flex min-w-0 flex-col gap-1">
      <span className="text-xs text-muted-foreground">{title}</span>
      {children}
    </div>
  )
}
