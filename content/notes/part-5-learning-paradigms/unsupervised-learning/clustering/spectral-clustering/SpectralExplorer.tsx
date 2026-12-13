import { useCallback, useMemo } from 'react'
import { cartesian, points as pointLayer, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import type { Tokens } from 'omai-render/theme'
import { generate } from 'omai-engine/data'
import { circles, moons } from 'omai-engine/datasets'
import { keyFromPath } from 'omai-engine/random'
import { toArray } from 'omai-engine/tensor'
import type { Vec2 } from '../_shared/centres'
import { kmeans, spectralFit } from '../_shared/spectral-affinities'

type Shape = 'circles' | 'moons'
type ViewMode = 'compare' | 'embedding'

const SHAPES: { value: Shape; label: string }[] = [
  { value: 'circles', label: 'concentric circles' },
  { value: 'moons', label: 'interlocking moons' },
]
const VIEWS: { value: ViewMode; label: string }[] = [
  { value: 'compare', label: '$k$-means against spectral clustering' },
  { value: 'embedding', label: 'spectral clusters and their embedding' },
]

/** Two clusters as two point sets in palette slots 0 and 1. */
function clusterSets(t: Tokens, x: number[], y: number[], labels: ArrayLike<number>): PointSet[] {
  return [0, 1].flatMap((c) => {
    const idx = x.flatMap((_, i) => (labels[i] === c ? [i] : []))
    return idx.length > 0
      ? [
          {
            name: `cluster ${c + 1}`,
            x: idx.map((i) => x[i]),
            y: idx.map((i) => y[i]),
            colour: c === 0 ? t.tab0 : t.tab1,
            size: 6,
          },
        ]
      : []
  })
}

const columns = (rows: Vec2[]) => ({ x0: rows.map((r) => r[0]), x1: rows.map((r) => r[1]) })

export function SpectralExplorer() {
  const t = useTokens()
  const { values, set } = useParams({ shape: 'circles' as Shape, lengthscale: 0.1, view: 'compare' as ViewMode })
  const { shape, lengthscale, view } = values

  // 200 points in sklearn's layout (evenly spaced angles plus Gaussian noise), outer ring or moon first.
  const data = useMemo((): Vec2[] => {
    const generated =
      shape === 'circles'
        ? generate(circles, {
            knobs: { n: 200, noise: 0.05, factor: 0.5, shuffle: false },
            key: keyFromPath(7, 1),
          })
        : generate(moons, { knobs: { n: 200, noise: 0.08, shuffle: false }, key: keyFromPath(7, 2) })
    return (toArray(generated.data.x) as number[][]).map((r): Vec2 => [r[0], r[1]])
  }, [shape])

  const cols = useMemo(() => columns(data), [data])

  const kmLabels = useMemo(() => kmeans(data, 2, 5, keyFromPath(7, 3)), [data])

  const sc = useMemo(() => spectralFit(data, lengthscale, 2, keyFromPath(7, 4)), [data, lengthscale])

  const scLabels = sc.labels

  const embedding = useMemo(() => ({ u0: sc.embedding.map((r) => r[0]), u1: sc.embedding.map((r) => r[1]) }), [sc])

  const eigenvalues = sc.eigenvalues

  const buildLeft = useCallback(
    (fig: Figure) =>
      cartesian([pointLayer(clusterSets(t, cols.x0, cols.x1, view === 'compare' ? kmLabels : scLabels))], {
        figure: fig,
        aspect: 'equal',
        legend: false,
        x: { label: view === 'compare' ? '$x_0$ ($k$-means)' : '$x_0$ (data space)' },
        y: { label: '$x_1$' },
      }),
    [t, cols, view, kmLabels, scLabels],
  )

  const buildRight = useCallback(
    (fig: Figure) => {
      const embedded = view === 'embedding'
      return cartesian(
        [pointLayer(clusterSets(t, embedded ? embedding.u0 : cols.x0, embedded ? embedding.u1 : cols.x1, scLabels))],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: {
            label: embedded ? '$u_1$ (eigenvector 1)' : '$x_0$ (spectral)',
            ...(embedded ? { limits: [-1.2, 1.2] } : {}),
          },
          y: { label: embedded ? '$u_2$ (eigenvector 2)' : '$x_1$', ...(embedded ? { limits: [-1.2, 1.2] } : {}) },
        },
      )
    },
    [t, cols, embedding, view, scLabels],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Spectral clustering against k-means"
      controls={
        <>
          <Select label="dataset" value={shape} onChange={(v) => set({ shape: v })} options={SHAPES} />
          <NumberField
            label="affinity width $\sigma$"
            value={lengthscale}
            onChange={(v) => set({ lengthscale: Math.max(0.02, Math.min(1.0, v)) })}
            min={0.02}
            max={1.0}
            step={0.01}
            ladder={[0.05, 0.1, 0.15, 0.25, 0.5]}
          />
          <Select label="view" value={view} onChange={(v) => set({ view: v })} options={VIEWS} />
        </>
      }
      readouts={[
        {
          label: 'two largest eigenvalues of $D^{-1/2} W D^{-1/2}$',
          value: eigenvalues
            .slice(0, 2)
            .map((v) => v.toFixed(4))
            .join(', '),
        },
        {
          label: 'second eigenvalue of the normalised Laplacian',
          value: sc.laplacianEigenvalues.length >= 2 ? sc.laplacianEigenvalues[1].toFixed(4) : '—',
        },
      ]}
      caption="Two hundred points on two concentric circles or two interlocking moons, clustered into two groups with a Gaussian affinity of width $\sigma$. In the comparison view the left panel shows $k$-means, whose clusters are the two half-planes of a straight cut, and the right panel shows spectral clustering. In the embedding view the left panel shows the spectral clusters and the right panel each point at its row of the row-normalised eigenvector matrix $(u_1, u_2)$: points of one connected group land together on the unit circle. The readouts give the two largest eigenvalues of the normalised affinity ($W$ with each row and column divided by the square root of its degree), which equal 1 minus the two smallest of the normalised Laplacian. A second eigenvalue near 1 means two nearly disconnected groups; a large $\sigma$ joins the groups and lowers it."
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 360} narrowAspect={1} build={buildLeft} />
        <ResponsiveChart className="min-w-0" aspect={720 / 360} narrowAspect={1} build={buildRight} />
      </div>
    </FigureFrame>
  )
}
