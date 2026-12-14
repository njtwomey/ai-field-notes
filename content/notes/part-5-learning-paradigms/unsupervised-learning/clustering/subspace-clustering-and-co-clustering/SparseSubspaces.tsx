import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, lines, points, type Curve, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens } from 'omai-render/react'
import palette from '@design/palette.json'
import { ari, linesData, rawKMeans, sparseSubspaceClustering } from '../_shared/subspaces'

const PER_LINE = 30

/**
 * Sparse subspace clustering of points near three lines through the origin of 3-D space, drawn in the plane of the
 * first two coordinates: the points coloured by cluster with the links of their sparse codes, and the affinity
 * |C| + |C|ᵀ as an image with the points sorted by line.
 */
export function SparseSubspaces() {
  const t = useTokens()
  const { values, set } = useParams({ lambda: 0.05, noise: 0.03, seed: 0, showKMeans: false as boolean })
  const data = useMemo(() => linesData(PER_LINE, values.noise, values.seed), [values.noise, values.seed])
  const ssc = useMemo(() => sparseSubspaceClustering(data.x, 3, values.lambda, data.y), [data, values.lambda])
  const km = useMemo(() => rawKMeans(data.x, 3), [data])
  const labels = values.showKMeans ? km : ssc.labels
  const slots = useMemo(() => [t.tab0, t.tab1, t.tab2], [t])

  const buildPoints = useCallback(
    (fig: Figure) => {
      const lx: number[] = []
      const ly: number[] = []
      const n = data.x.length
      for (let i = 0; i < n; i++)
        for (let j = i + 1; j < n; j++) {
          if (ssc.affinity[i][j] <= 1e-8) continue
          lx.push(data.x[i][0], data.x[j][0], NaN)
          ly.push(data.x[i][1], data.x[j][1], NaN)
        }
      const links: Curve[] = lx.length
        ? [{ name: 'links of the sparse codes', x: lx, y: ly, colour: t.muted, width: 0.8 }]
        : []
      const sets: PointSet[] = []
      for (let c = 0; c < 3; c++) {
        const idx = labels.flatMap((l, i) => (l === c ? [i] : []))
        if (idx.length)
          sets.push({
            name: `cluster ${c + 1}`,
            x: idx.map((i) => data.x[i][0]),
            y: idx.map((i) => data.x[i][1]),
            colour: slots[c],
            size: 6,
          })
      }
      return cartesian([...(values.showKMeans || !links.length ? [] : [lines(links)]), points(sets)], {
        figure: fig,
        aspect: 'equal',
        legend: false,
        x: { label: '$x_1$', limits: [-1.7, 1.7] },
        y: { label: '$x_2$', limits: [-1.7, 1.7] },
      })
    },
    [data, ssc, labels, slots, t, values.showKMeans],
  )

  const buildAffinity = useCallback(
    (fig: Figure) => {
      const n = data.x.length
      // Points are generated line by line, so index order is already sorted by line. Row 0 is drawn at the bottom.
      const z = ssc.affinity
      const top = Math.max(1e-6, ...ssc.affinity.flat())
      return cartesian(
        [
          heatmap(z, {
            x: [0.5, n - 0.5],
            y: [0.5, n - 0.5],
            ramp: palette.sequential,
            range: [0, top],
            smooth: 'cells',
            label: '$|c_{ij}| + |c_{ji}|$',
          }),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'point $j$ (sorted by line)', limits: [0, n] },
          y: { label: 'point $i$', limits: [0, n] },
        },
      )
    },
    [data, ssc],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sparse subspace clustering of three lines"
      caption={`${3 * PER_LINE} points lie near three lines through the origin of 3-D space, plotted in the plane of the first two coordinates. Each point is written as a sparse combination of the others by the lasso with weight $\\lambda$; grey segments join a point to the points its code uses. Left: points coloured by the clusters (blue, orange, green) spectral clustering finds in the affinity $|\\mathbf{C}| + |\\mathbf{C}|^\\top$ (or by k-means on the raw coordinates, with the toggle). Right: the affinity with the points sorted by line, nearly block diagonal when the codes stay within each line. A large $\\lambda$ empties some codes and the graph falls apart; noise lets codes reach across lines.`}
      controls={
        <div className="flex flex-wrap items-end gap-3">
          <NumberField
            label="lasso weight $\lambda$"
            value={values.lambda}
            onChange={(v) => set({ lambda: v })}
            min={0.001}
            max={3}
            step={0.01}
            ladder={[0.01, 0.05, 0.2, 0.5, 1]}
          />
          <NumberField
            label="noise sd"
            value={values.noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.5}
            step={0.01}
            ladder={[0.01, 0.03, 0.1, 0.2, 0.3]}
          />
          <NumberField
            label="data seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={99}
            integer
          />
          <Toggle label="colour by k-means" value={values.showKMeans} onChange={(v) => set({ showKMeans: v })} />
        </div>
      }
      readouts={[
        { label: 'ARI, sparse subspace clustering', value: ari(data.y, ssc.labels).toFixed(2) },
        { label: 'ARI, k-means on the points', value: ari(data.y, km).toFixed(2) },
        { label: 'nonzeros per code', value: ssc.nonzeros.toFixed(1) },
        { label: 'code mass on the own line', value: ssc.preserving.toFixed(2) },
        { label: 'empty codes', value: String(ssc.empty) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart square build={buildPoints} />
        <ResponsiveChart square build={buildAffinity} />
      </div>
    </FigureFrame>
  )
}
