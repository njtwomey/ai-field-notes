import { useCallback } from 'react'
import { cartesian, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { ResponsiveChart, useTokens } from 'omai-render/react'
import palette from '@design/palette.json'

/**
 * An accuracy matrix R as a heatmap with its values printed: row i (top to bottom) is the model after training on task
 * i + 1, column j is the test set of task j + 1.
 */
export function AccuracyMatrix(props: { matrix: number[][] | undefined; title: string; stale?: boolean }) {
  const t = useTokens()
  const { matrix, title, stale } = props
  const build = useCallback(
    (fig: Figure) => {
      const n = matrix?.length ?? 0
      const ticks = Array.from({ length: n }, (_, i) => i + 1)
      const cells = ticks.flatMap((i) => ticks.map((j) => ({ i, j, v: matrix?.[i - 1]?.[j - 1] ?? 0 })))
      return cartesian(
        matrix && n > 0
          ? [
              heatmap(matrix, {
                x: ticks,
                y: ticks,
                smooth: 'cells',
                ramp: palette.sequential,
                range: [0, 1],
                colourBar: false,
                opacity: stale ? 0.5 : 1,
                cellText: (v, r, c) => `after task ${r + 1}, tested on task ${c + 1}: ${Math.round(100 * v)}%`,
              }),
              points([
                {
                  x: cells.map((c) => c.j),
                  y: cells.map((c) => c.i),
                  symbol: 'none',
                  labels: cells.map((c) => String(Math.round(100 * c.v))),
                  colour: t.fg,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          title,
          legend: false,
          x: { label: 'tested on task', limits: [0.5, n + 0.5], ticks: { interval: 1 } },
          y: { label: 'after training on task', limits: [0.5, n + 0.5], ticks: { interval: 1 }, inverse: true },
        },
      )
    },
    [matrix, title, stale, t],
  )
  return <ResponsiveChart square build={build} />
}

/** A share as a whole percentage, or a dash before the first result. */
export const percent = (v: number | undefined): string => (v === undefined ? '–' : `${Math.round(100 * v)}%`)

/** A signed difference in percentage points, or a dash. */
export const points100 = (v: number | undefined): string =>
  v === undefined ? '–' : `${v >= 0 ? '+' : '−'}${Math.abs(Math.round(100 * v))} points`
