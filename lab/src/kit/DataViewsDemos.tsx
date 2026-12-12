import { useCallback, useMemo, useState } from 'react'
import { iris } from 'omai-engine/datasets'
import { toArray, toFlat } from 'omai-engine/tensor'
import {
  type AxisBrush,
  brushFromAxisEvent,
  brushRows,
  parallelCoordinates,
  scatterMatrix,
  type Table,
} from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { ColumnOrder, FigureFrame, ResponsiveChart } from 'omai-render/react'

/** Iris from omai-engine's datasets as a table: four measurements per flower, its species as the group. */
const IRIS: Table = (() => {
  const data = iris()
  return {
    columns: data.featureNames,
    rows: toArray(data.x) as number[][],
    groups: toFlat(data.y),
    groupNames: Object.fromEntries(data.classes.map((c, i) => [String(i), c])),
  }
})()

/**
 * The multi-feature data views of omai-render on Iris: parallel coordinates whose axis brush selects rows, and the
 * scatter matrix showing that selection in every panel.
 */
export function DataViewsFigures() {
  const [brush, setBrush] = useState<AxisBrush>({})
  const [order, setOrder] = useState<readonly string[]>(IRIS.columns)
  const [inverted, setInverted] = useState<readonly string[]>([])
  const selection = useMemo(() => (Object.keys(brush).length === 0 ? undefined : brushRows(IRIS, brush)), [brush])
  const onEvents = useMemo(
    () => ({ axisareaselected: (event: unknown) => setBrush((b) => brushFromAxisEvent(b, event)) }),
    [],
  )
  const buildParallel = useCallback(
    (fig: Figure) => parallelCoordinates(IRIS, { figure: fig, brush, order, inverted }),
    [brush, order, inverted],
  )
  const buildPairs = useCallback(
    (fig: Figure) => scatterMatrix(IRIS, selection === undefined ? { figure: fig } : { figure: fig, selection }),
    [selection],
  )
  return (
    <>
      <FigureFrame
        width="fill"
        height="auto"
        title="parallelCoordinates: Iris"
        purpose="One axis per feature and one line per flower; brush an axis to select rows, reorder or flip the axes."
        controls={
          <ColumnOrder label="axes" order={order} onOrder={setOrder} inverted={inverted} onInvert={setInverted} />
        }
        readouts={[{ label: 'rows selected', value: selection === undefined ? 'all 150' : selection.length }]}
        caption="Drag along an axis to brush an interval (drag again to replace it; click the axis outside it to clear). Rows outside every brushed interval fade. Drag a chip above to move its axis; its arrow flips the axis."
      >
        <ResponsiveChart aspect={720 / 340} narrowAspect={1.2} build={buildParallel} onEvents={onEvents} />
      </FigureFrame>
      <FigureFrame
        width="fill"
        height="auto"
        title="scatterMatrix: Iris"
        purpose="Four features, 16 panels: per-class histograms on the diagonal, scatters off it; ticks on the outer panels only."
        caption="The rows brushed in the parallel coordinates above keep their colour in every panel and the rest fade, so one selection reads in every pair of features."
      >
        <div className="mx-auto w-full max-w-xl">
          <ResponsiveChart aspect={1} build={buildPairs} />
        </div>
      </FigureFrame>
    </>
  )
}
