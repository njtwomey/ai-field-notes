import { useCallback } from 'react'
import { cartesian, matrix as matrixLayer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { ResponsiveChart } from 'omai-render/react'
import palette from '@design/palette.json'

/**
 * An accuracy matrix R as a heatmap with its values printed: row i (top to bottom) is the model after training on task
 * i + 1, column j is the test set of task j + 1.
 */
export function AccuracyMatrix(props: { matrix: number[][] | undefined; title: string; stale?: boolean }) {
  const { matrix, title, stale } = props
  const build = useCallback(
    (fig: Figure) => {
      const n = matrix?.length ?? 0
      const labels = Array.from({ length: n }, (_, i) => String(i + 1))
      return cartesian(
        matrix && n > 0
          ? [
              // omai's matrix puts row 0 at the top and writes each value in a colour that contrasts with its cell.
              matrixLayer(matrix, {
                rowLabels: labels,
                colLabels: labels,
                ramp: palette.sequential,
                range: [0, 1],
                colourBar: false,
                format: (v) => String(Math.round(100 * v)),
              }),
            ]
          : [],
        {
          figure: fig,
          title,
          legend: false,
          x: { label: 'tested on task' },
          y: { label: 'after training on task' },
        },
      )
    },
    [matrix, title],
  )
  return (
    <div style={{ opacity: stale ? 0.5 : 1 }}>
      <ResponsiveChart square build={build} />
    </div>
  )
}

/** A share as a whole percentage, or a dash before the first result. */
export const percent = (v: number | undefined): string => (v === undefined ? '–' : `${Math.round(100 * v)}%`)

/** A signed difference in percentage points, or a dash. */
export const points100 = (v: number | undefined): string =>
  v === undefined ? '–' : `${v >= 0 ? '+' : '−'}${Math.abs(Math.round(100 * v))} points`
