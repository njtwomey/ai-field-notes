import { useCallback, useMemo } from 'react'
import { cartesian, heatmap } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams } from 'omai-render/react'
import palette from '@design/palette.json'
import { coclusterRun } from '../_shared/subspaces'

/**
 * Spectral co-clustering of a 48 × 36 matrix with four planted blocks on its diagonal, shuffled: the matrix as
 * observed, and the same matrix with rows and columns sorted by the co-clusters found.
 */
export function CoclusterBlocks() {
  const { values, set } = useParams({ noise: 1, seed: 0 })
  const run = useMemo(() => coclusterRun(values.noise, values.seed), [values.noise, values.seed])
  const top = useMemo(() => Math.max(...run.x.flat()), [run])

  const buildOne = useCallback(
    (fig: Figure, m: number[][], title: string, xl: string, yl: string) => {
      const rows = m.length
      const cols = m[0].length
      return cartesian(
        [
          heatmap(m, {
            x: [0.5, cols - 0.5],
            y: [0.5, rows - 0.5],
            ramp: palette.sequential,
            range: [0, top],
            smooth: 'cells',
            label: 'value',
          }),
        ],
        { figure: fig, title, x: { label: xl, limits: [0, cols] }, y: { label: yl, limits: [0, rows] } },
      )
    },
    [top],
  )
  const buildObserved = useCallback(
    (fig: Figure) => buildOne(fig, run.x, 'observed (shuffled)', 'column', 'row'),
    [buildOne, run],
  )
  const buildSorted = useCallback(
    (fig: Figure) => buildOne(fig, run.sorted, 'sorted by the co-clusters', 'column, by cluster', 'row, by cluster'),
    [buildOne, run],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Spectral co-clustering recovers diagonal blocks"
      caption="A $48 \times 36$ non-negative matrix holds four blocks: each row and each column belongs to one group, and the cells where a row group meets its column group hold a value between 2 and 4; all other cells are 0. Gaussian noise is added (negative values clipped to 0) and rows and columns are shuffled. Row 0 is at the bottom. Left: the matrix as observed. Right: the rows and columns reordered by the four co-clusters that spectral co-clustering finds from the singular vectors of the normalised matrix. The consensus score compares the found biclusters with the planted ones: 1 when they match."
      controls={
        <div className="flex flex-wrap items-end gap-3">
          <NumberField
            label="noise sd"
            value={values.noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={5}
            step={0.1}
            ladder={[0.5, 1, 2, 3, 4]}
          />
          <NumberField
            label="data seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={99}
            integer
          />
        </div>
      }
      readouts={[{ label: 'consensus score', value: run.score.toFixed(2) }]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={36 / 48 + 0.25} build={buildObserved} />
        <ResponsiveChart aspect={36 / 48 + 0.25} build={buildSorted} />
      </div>
    </FigureFrame>
  )
}
