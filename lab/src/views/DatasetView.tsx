import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { Readouts, ResponsiveChart, useTokens } from 'omai-render/react'
import { isTabularData, type TabularData } from './class-table'
import { useDatasetSeries, type DatasetExtras } from './dataset-series'
import { registerKind, registerView } from './registry'

export type DatasetPanelProps = DatasetExtras & {
  /** An omai-engine classification or regression dataset. */
  data: TabularData
  /** The two feature columns to plot. Default [0, 1] (or [0] against y for one feature). */
  dims?: [number, number]
  /** Colour by class label (default for a classification dataset), by the coordinate `t`, or not at all. */
  colorBy?: 'label' | 't' | 'none'
  /** Equal units on both axes (default true for two features). */
  equal?: boolean
  /** The chart alone, without the metadata readouts. */
  bare?: boolean
}

/**
 * A dataset (omai-engine `data`) as a scatter of two features coloured by class or by a coordinate t, with the curve
 * f(x) for one feature when given, and its shape, class count and key.
 */
export function DatasetPanel({ data, dims, colorBy, equal, bare, t, f }: DatasetPanelProps) {
  const tk = useTokens()
  const extras = useMemo(() => ({ ...(t ? { t } : {}), ...(f ? { f } : {}) }), [t, f])
  const { points: set, f: truth, xLabel, yLabel, oneD } = useDatasetSeries(data, dims, colorBy, extras)
  const square = equal ?? !oneD
  // f(x) through the rows in x order.
  const curve = useMemo(() => {
    if (!truth) return null
    const order = truth.x.map((_, i) => i).sort((a, b) => (truth.x[a] ?? 0) - (truth.x[b] ?? 0))
    return { x: order.map((i) => truth.x[i] ?? 0), y: order.map((i) => truth.y[i] ?? 0) }
  }, [truth])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            {
              ...set,
              ...(set.groups === undefined && set.values === undefined ? { colour: tk.tab0 } : {}),
              size: 6,
            },
          ]),
          ...(curve ? [lines([{ name: 'f(x)', x: curve.x, y: curve.y, colour: tk.tab1, width: 2 }])] : []),
        ],
        {
          figure: fig,
          legend: set.groups !== undefined || curve !== null,
          x: { label: xLabel },
          y: { label: yLabel },
          ...(square ? { aspect: 'equal' as const } : {}),
        },
      ),
    [set, curve, xLabel, yLabel, square, tk],
  )
  const chart = square ? <ResponsiveChart square build={build} /> : <ResponsiveChart aspect={720 / 280} build={build} />
  if (bare) return chart
  const key = data.meta.key
  return (
    <div className="flex min-w-0 flex-col gap-3">
      {chart}
      <Readouts
        items={[
          { label: 'shape', value: data.x.shape.join(' × ') },
          ...(data.kind === 'classification' ? [{ label: 'classes', value: data.classes.length }] : []),
          ...(key ? [{ label: 'key', value: `[${key.join(', ')}]` }] : []),
        ]}
      />
    </div>
  )
}

registerKind('dataset', isTabularData)
registerView<TabularData>({
  key: 'dataset/scatter',
  kind: 'dataset',
  description: 'Two features as a scatter coloured by class, with the shape, class count and key.',
  title: (d) => d.meta.name,
  render: (d) => <DatasetPanel data={d} />,
})
