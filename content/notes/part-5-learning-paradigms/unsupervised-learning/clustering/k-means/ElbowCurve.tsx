import { useCallback, useMemo } from 'react'
import { cartesian, lines, points as pointLayer, type PointSet } from 'omai-render/charts'
import { extentOf, niceRange, padRange, type Figure, type Range } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { kMeans } from 'omai-engine/cluster'
import { keyFromPath } from 'omai-engine/random'
import { blobData } from './blobs'

const K_MAX = 8
const KS = Array.from({ length: K_MAX }, (_, i) => i + 1)

/** Palette slot k of the site's categorical palette. */
const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k % 8] ?? t.fg

/** Fixed axis limits around the data. */
const limitsOf = (v: number[]): Range => niceRange(padRange(extentOf(v) ?? [-1, 1], 0.04))

/**
 * Inertia against k on three Gaussian blobs (`blobs.ts`), each k the best of several k-means++ runs, with the
 * clustering at the chosen k beside it.
 */
export function ElbowCurve() {
  const t = useTokens()
  const data = blobData()
  const { points } = data
  const { values, set } = useParams({ k: 3, restarts: 5 })
  const { k, restarts } = values

  // omai's k-means with `restarts` k-means++ starts per k, the lowest inertia kept.
  const fits = useMemo(
    () =>
      KS.map((kk) => {
        const { params } = kMeans
          .with({ nClusters: kk, nInit: restarts })
          .fit({ x: points }, { key: keyFromPath(0, kk) })
        return { centroids: params.centres, labels: params.labels, inertia: params.inertia }
      }),
    [points, restarts],
  )
  const chosen = fits[k - 1]

  // k = 1 has one fit whatever the restarts, so this range holds as the restarts change.
  const inertiaLimits = useMemo((): Range => niceRange([0, Math.max(...fits.map((f) => f.inertia))]), [fits])
  const xLimits = useMemo(() => limitsOf(data.x), [data])
  const yLimits = useMemo(() => limitsOf(data.y), [data])

  const buildCurve = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'inertia', x: KS, y: fits.map((f) => f.inertia), colour: t.tab0, width: 2 }]),
          pointLayer([{ name: 'chosen k', x: [k], y: [chosen.inertia], colour: t.fg, symbol: 'diamond', size: 16 }]),
        ],
        {
          figure: fig,
          x: { label: '$k$', limits: [1, K_MAX], ticks: { interval: 1 } },
          y: { label: 'inertia', limits: inertiaLimits },
        },
      ),
    [fits, k, chosen, t, inertiaLimits],
  )

  const buildScatter = useCallback(
    (fig: Figure) => {
      const sets: PointSet[] = chosen.centroids.flatMap((_, j) => {
        const idx = points.flatMap((_, i) => (chosen.labels[i] === j ? [i] : []))
        return idx.length > 0
          ? [
              {
                name: `cluster ${j + 1}`,
                x: idx.map((i) => data.x[i]),
                y: idx.map((i) => data.y[i]),
                colour: slotColour(t, j),
                size: 6,
              },
            ]
          : []
      })
      return cartesian(
        [
          pointLayer(sets),
          pointLayer([
            {
              name: 'centroids',
              x: chosen.centroids.map((c) => c[0]),
              y: chosen.centroids.map((c) => c[1]),
              colour: t.fg,
              symbol: 'diamond',
              size: 16,
            },
          ]),
        ],
        { figure: fig, x: { label: '$x_1$', limits: xLimits }, y: { label: '$x_2$', limits: yLimits } },
      )
    },
    [chosen, points, data, t, xLimits, yLimits],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The elbow curve"
      caption="Left: inertia against $k$ (blue), with the chosen $k$ as an ink diamond. Inertia always falls as $k$ grows, so its minimum is useless. The elbow method looks instead for the $k$ after which the fall flattens: here $k = 3$, the number of blobs. Drag the red line labelled $k$, or use the slider, to see the clustering at each $k$ on the right, with the centroids as ink diamonds. Each $k$ is the best of several k-means++ runs."
      controls={
        <>
          <NumberField label="$k$" value={k} onChange={(v) => set({ k: v })} min={1} max={K_MAX} step={1} integer />
          <NumberField
            label="restarts per k"
            value={restarts}
            onChange={(v) => set({ restarts: v })}
            min={1}
            max={10}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'inertia', value: formatNumber(chosen.inertia) },
        { label: 'drop from k − 1', value: k > 1 ? formatNumber(fits[k - 2].inertia - chosen.inertia) : '—' },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 320}
          narrowAspect={350 / 320}
          build={buildCurve}
          overlay={
            <DraggableLine
              colour={t.tab7}
              axis="x"
              value={k}
              min={1}
              max={K_MAX}
              step={1}
              label="$k$"
              onChange={(v) => set({ k: Math.round(v) })}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 320} narrowAspect={350 / 320} build={buildScatter} />
      </div>
    </FigureFrame>
  )
}
