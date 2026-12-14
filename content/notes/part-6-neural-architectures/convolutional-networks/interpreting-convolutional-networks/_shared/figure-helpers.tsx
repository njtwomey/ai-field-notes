import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, contours, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggablePoints, ResponsiveChart, useJob, useTokens } from 'omai-render/react'
import { contentStage } from '@/workers/stage'
import type { TrainedRun } from './cnn-runs.stage'
import type { TrainSetup } from './small-cnn'

/** The training run of a setup: the result once finished, and the share of steps done. */
export type TrainingProgress = { trained: TrainedRun | undefined; progress: number; done: boolean }

/** Finished runs by setup, so two figures (or a revisit) with the same recipe train once per page load. */
const finished = new Map<string, TrainedRun>()

/**
 * Trains the chapter's small network on a setup in the stage worker and returns the run once it has finished. A new
 * setup starts a new run; a setup trained before returns at once.
 */
export function useTrainedCnn(setup: TrainSetup): TrainingProgress {
  const key = JSON.stringify(setup)
  const cached = finished.get(key)
  const stages = useMemo(
    () => [
      contentStage<undefined, TrainedRun>({
        name: 'training the network',
        module: 'interpreting-convolutional-networks/_shared/cnn-runs',
        fn: 'train',
        input: () => JSON.parse(key) as TrainSetup,
      }),
    ],
    [key],
  )
  const job = useJob<TrainedRun>({ stages, inputs: [key], active: cached === undefined })
  const fresh = job.phase === 'done' && job.result?.setup === key ? job.result : undefined
  if (fresh && !finished.has(key)) finished.set(key, fresh)
  const trained = cached ?? fresh
  return { trained, progress: trained ? 1 : job.phase === 'running' ? job.progress : 0, done: trained !== undefined }
}

/** An outline drawn on an image tile: a closed polyline in (column, row) pixel coordinates. */
export type TileOutline = { name: string; x: number[]; y: number[] }

/** A draggable point on an image tile, in (column, row) pixel coordinates. */
export type TileHandle = { at: [number, number]; onDrag: (p: [number, number]) => void; label: string }

/** The ramp of a diverging tile, pale at zero. */
export const divergingRamp = (mode: 'light' | 'dark') => [
  ...palette.diverging.negative,
  palette.diverging.midpoint[mode],
  ...palette.diverging.positive,
]

/**
 * A small greyscale or heat-map image on pixel axes, row 0 at the top, square pixels, with optional outlines, contour
 * lines of a second field and handles. The chart's y is height − 1 − row, so the rows are drawn reversed on a plain axis.
 */
export function ImageTile({
  values,
  width,
  height,
  scale = 'sequential',
  range,
  title,
  outlines,
  contour,
  handles,
  ariaLabel,
}: {
  values: ArrayLike<number>
  width: number
  height: number
  scale?: 'sequential' | 'diverging'
  range?: [number, number]
  title?: string
  outlines?: TileOutline[]
  contour?: { field: ArrayLike<number>; levels: number[] }
  handles?: TileHandle[]
  ariaLabel: string
}) {
  const t = useTokens()
  const flip = useCallback((row: number) => height - 1 - row, [height])
  const build = useCallback(
    (fig: Figure) => {
      const rowsOf = (flat: ArrayLike<number>) =>
        Array.from({ length: height }, (_, i) =>
          Array.from({ length: width }, (_, j) => flat[(height - 1 - i) * width + j]),
        )
      const cols = Array.from({ length: width }, (_, j) => j)
      const rows = Array.from({ length: height }, (_, i) => i)
      return cartesian(
        [
          heatmap(rowsOf(values), {
            x: cols,
            y: rows,
            smooth: 'cells',
            ramp: scale === 'diverging' ? divergingRamp(t.mode) : palette.sequential,
            ...(range ? { range } : {}),
            colourBar: false,
          }),
          ...(contour
            ? [
                contours(rowsOf(contour.field), {
                  x: cols,
                  y: rows,
                  levels: contour.levels,
                  colour: t.fg,
                  labels: false,
                  width: 2,
                }),
              ]
            : []),
          ...(outlines?.length
            ? [lines(outlines.map((o) => ({ name: o.name, x: o.x, y: o.y.map(flip), colour: t.fg, width: 2 })))]
            : []),
        ],
        {
          figure: fig,
          ...(title ? { title } : {}),
          aspect: 'equal',
          legend: false,
          tooltip: false,
          x: { limits: [-0.5, width - 0.5], show: false, splitLine: false },
          y: { limits: [-0.5, height - 0.5], show: false, splitLine: false },
        },
      )
    },
    [values, width, height, scale, range, title, outlines, contour, flip, t],
  )
  return (
    <ResponsiveChart
      className="min-w-0"
      square
      label={ariaLabel}
      build={build}
      overlay={
        handles?.length ? (
          <DraggablePoints
            points={handles.map((h) => [h.at[0], flip(h.at[1])] as [number, number])}
            labels={handles.map((h) => h.label)}
            colour={t.tab0}
            onChange={(pts) =>
              pts.forEach((p, i) => {
                const h = handles[i]
                if (h && (p[0] !== h.at[0] || flip(p[1]) !== h.at[1])) h.onDrag([p[0], flip(p[1])])
              })
            }
          />
        ) : undefined
      }
    />
  )
}

/** The outline of the pixel block rows r0..r1, columns c0..c1 (inclusive), clipped to the image. */
export function boxOutline(r0: number, r1: number, c0: number, c1: number, size: number) {
  const a = Math.max(0, r0) - 0.5
  const b = Math.min(size - 1, r1) + 0.5
  const c = Math.max(0, c0) - 0.5
  const d = Math.min(size - 1, c1) + 0.5
  return { x: [c, d, d, c, c], y: [a, a, b, b, a] }
}
