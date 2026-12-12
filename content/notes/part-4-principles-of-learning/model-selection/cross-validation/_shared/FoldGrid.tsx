import { useCallback, useMemo } from 'react'
import { cartesian, lines, polygons, type Polygon } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { ResponsiveChart, useTokens } from 'omai-render/react'
import { type Fold } from 'omai-engine/learn/model-selection'

/** A row of categories under the grid, one per data row: class labels, for example. */
export type FoldStrip = {
  /** One category per data row, numbered from 0. */
  values: readonly number[]
  /** A name per category. */
  names: readonly string[]
  /** The strip's title. */
  title: string
}

type FoldGridProps = {
  /** The splits, as a splitter returns them. */
  splits: readonly Fold[]
  /** The number of data rows. */
  n: number
  /** The plot's title. */
  title: string
  /** The y-axis label (default "split"). */
  rowLabel?: string
  /** Positions between data rows at which to draw a thin boundary, e.g. where one group ends and the next begins. */
  boundaries?: readonly number[]
  /** A categorical strip under the grid. */
  strip?: FoldStrip
  /** Pixels per split row (default 22). */
  rowHeight?: number
}

/** A colour and legend name per cell code. */
type Styles = Readonly<Record<number, { readonly name: string; readonly colour: string }>>

/**
 * One rectangle per run of equal codes along each row of a grid (row r drawn from ys[r] − 0.5 to ys[r] + 0.5, column
 * i from i − 0.5 to i + 0.5); cells whose code has no style (NaN, an empty cell) are left out.
 */
function cellShapes(grid: readonly (readonly number[])[], ys: readonly number[], styles: Styles): Polygon[] {
  const out: Polygon[] = []
  grid.forEach((row, r) => {
    const y = ys[r] ?? r
    let start = 0
    for (let i = 1; i <= row.length; i++) {
      if (i < row.length && row[i] === row[start]) continue
      const style = styles[row[start] ?? NaN]
      if (style)
        out.push({
          name: style.name,
          colour: style.colour,
          opacity: 0.85,
          edges: false,
          points: [
            [start - 0.5, y - 0.5],
            [i - 0.5, y - 0.5],
            [i - 0.5, y + 0.5],
            [start - 0.5, y + 0.5],
          ],
        })
      start = i
    }
  })
  return out
}

/**
 * The fold assignment of a splitter as a grid: one row per split, one column per data row; a cell is a training row
 * (slot 0), a test row (slot 1) or empty when the split leaves the row out. Drawn from the folds' training and test
 * indices (`Fold` of `omai-engine/learn/model-selection`).
 */
export function FoldGrid({ splits, n, title, rowLabel = 'split', boundaries, strip, rowHeight = 22 }: FoldGridProps) {
  const t = useTokens()
  const view = useMemo(() => {
    // 0 for a training row, 1 for a test row, NaN (an empty cell) for a row the split leaves out.
    const z = splits.map((split) => {
      const row = new Array<number>(n).fill(NaN)
      for (const i of split.train) row[i] = 0
      for (const i of split.test) row[i] = 1
      return row
    })
    const ys = z.map((_, f) => f + 1)
    return { z, ys }
  }, [splits, n])
  const rows = view.ys.length
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          polygons(
            cellShapes(view.z, view.ys, {
              0: { name: 'train', colour: t.tab0 },
              1: { name: 'test', colour: t.tab1 },
            }),
          ),
          ...(boundaries && boundaries.length > 0
            ? [
                lines([
                  {
                    name: 'group boundary',
                    x: boundaries.flatMap((b) => [b, b, NaN]),
                    y: boundaries.flatMap(() => [0.5, rows + 0.5, NaN]),
                    colour: t.muted,
                    width: 1,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title,
          x: { label: 'data row', limits: [-0.5, n - 0.5] },
          y: {
            label: rowLabel,
            limits: [0.5, rows + 0.5],
            format: (v) => (Number.isInteger(v) ? String(v) : ''),
          },
        },
      ),
    [view, boundaries, rows, n, title, rowLabel, t],
  )
  const buildStrip = useCallback(
    (fig: Figure) => {
      if (!strip) return cartesian([], { figure: fig })
      const colours = [t.tab2, t.tab3, t.tab4, t.tab5]
      const styles: Record<number, { name: string; colour: string }> = {}
      strip.names.forEach((name, k) => {
        styles[k] = { name, colour: colours[k] ?? t.fg }
      })
      return cartesian([polygons(cellShapes([strip.values], [0], styles))], {
        figure: fig,
        title: strip.title,
        x: { label: 'data row', limits: [-0.5, n - 0.5] },
        y: { limits: [-0.5, 0.5], format: (v) => (v === 0 ? strip.title : '') },
      })
    },
    [strip, n, t],
  )
  return (
    <>
      <ResponsiveChart
        aspect={720 / (70 + rowHeight * rows)}
        narrowAspect={400 / (70 + rowHeight * rows)}
        build={build}
      />
      {strip && <ResponsiveChart aspect={720 / 96} narrowAspect={400 / 96} build={buildStrip} />}
    </>
  )
}
