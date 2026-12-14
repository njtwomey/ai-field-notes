import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points, type Curve, type Layer, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  SeedInput,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { slotColour } from '../_shared/charts'
import { BOX, GRID_AXIS, readPoint, sample, summarise } from '../_shared/summaries'

type Panel = 'groups' | 'density' | 'directions' | 'mixture'
const PANELS: readonly Panel[] = ['groups', 'density', 'directions', 'mixture']
const TITLES: Record<Panel, string> = {
  groups: 'groups: k-means',
  density: 'density: kernel density estimate',
  directions: 'directions: principal components',
  mixture: 'groups and density: Gaussian mixture',
}
/** Log densities more than this far below the grid maximum share the lowest colour. */
const DENSITY_SPAN = 9

/** Points of the sample split by group, in the site palette slot of each group. */
function byGroup(
  x: readonly number[][],
  labels: readonly number[],
  k: number,
  colourOf: (g: number) => string,
): PointSet[] {
  return Array.from({ length: k }, (_, g) => x.filter((_, i) => labels[i] === g)).flatMap((rows, g): PointSet[] =>
    rows.length === 0
      ? []
      : [
          {
            name: `cluster ${g + 1}`,
            x: rows.map((r) => r[0]),
            y: rows.map((r) => r[1]),
            colour: colourOf(g),
            size: 5,
          },
        ],
  )
}

/**
 * One unlabelled sample summarised four ways (k-means, a kernel density estimate, principal components and a Gaussian
 * mixture), with one query point that can be dragged and is read through each summary.
 */
export function FourSummaries() {
  const t = useTokens()
  const { values, set } = useParams({ n: 150, k: 3, bandwidth: 0.4, seed: 3, qx: 0.5, qy: -3.5 })
  const { n, k, bandwidth, seed, qx, qy } = values

  const x = useMemo(() => sample(seed, n), [seed, n])
  const s = useMemo(() => summarise(x, { k, bandwidth, seed }), [x, k, bandwidth, seed])
  const read = useMemo(() => readPoint(s, [qx, qy]), [s, qx, qy])
  const colourOf = useCallback((g: number) => slotColour(t, g), [t])

  const field = useMemo(() => {
    const top = Math.max(...s.logDensityGrid.flat())
    return { rows: s.logDensityGrid.map((row) => row.map((v) => Math.max(v, top - DENSITY_SPAN))), top }
  }, [s])

  const buildFor = useCallback(
    (panel: Panel) => (fig: Figure) => {
      const layers: Layer[] = []
      const query: PointSet = { name: 'query point', x: [qx], y: [qy], colour: t.fg, size: 11, symbol: 'diamond' }
      if (panel === 'groups') {
        const centres = s.kmeans.params.centres
        layers.push(
          points([
            ...byGroup(s.x, s.kmeans.params.labels, k, colourOf),
            {
              name: 'centres',
              x: centres.map((c) => c[0]),
              y: centres.map((c) => c[1]),
              colour: t.fg,
              symbol: 'cross',
              size: 14,
            },
            query,
          ]),
        )
      } else if (panel === 'density') {
        layers.push(
          heatmap(field.rows, {
            x: GRID_AXIS,
            y: GRID_AXIS,
            ramp: palette.sequential,
            range: [field.top - DENSITY_SPAN, field.top],
            label: 'log density',
          }),
          points([
            { name: 'sample', x: s.x.map((r) => r[0]), y: s.x.map((r) => r[1]), colour: t.fg, size: 3, opacity: 0.5 },
            query,
          ]),
        )
      } else if (panel === 'directions') {
        const { mean, components, explainedVariance } = s.pca.params
        const u = components[0] ?? [1, 0]
        const v = components[1] ?? [0, 1]
        const reach = 2 * (BOX[1] - BOX[0])
        const half2 = 2 * Math.sqrt(explainedVariance[1] ?? 0)
        const axes: Curve[] = [
          {
            name: 'first principal axis',
            x: [mean[0] - reach * u[0], mean[0] + reach * u[0]],
            y: [mean[1] - reach * u[1], mean[1] + reach * u[1]],
            colour: t.fg,
            width: 2,
          },
          {
            name: 'second axis, ±2 standard deviations',
            x: [mean[0] - half2 * v[0], mean[0] + half2 * v[0]],
            y: [mean[1] - half2 * v[1], mean[1] + half2 * v[1]],
            colour: t.fg,
            width: 1.5,
            dash: 'dashed',
          },
          {
            name: 'distance from the first axis',
            x: [qx, read.foot[0]],
            y: [qy, read.foot[1]],
            colour: t.muted,
            width: 1.5,
            dash: 'dotted',
          },
        ]
        layers.push(
          points([
            { name: 'sample', x: s.x.map((r) => r[0]), y: s.x.map((r) => r[1]), colour: t.tab0, size: 5 },
            { name: 'projection on the first axis', x: [read.foot[0]], y: [read.foot[1]], colour: t.muted, size: 7 },
            query,
          ]),
          lines(axes),
        )
      } else {
        const rings: Curve[] = s.ellipses.map((ring, j) => {
          const closed = [...ring, ring[0] ?? [0, 0]]
          return {
            name: `component ${(s.componentOrder[j] ?? j) + 1}, 2 standard deviations`,
            x: closed.map((p) => p[0]),
            y: closed.map((p) => p[1]),
            colour: colourOf(s.componentOrder[j] ?? j),
            width: 2,
          }
        })
        layers.push(points([...byGroup(s.x, s.mixtureLabels, k, colourOf), query]), lines(rings))
      }
      return cartesian(layers, {
        figure: fig,
        title: TITLES[panel],
        legend: false,
        aspect: 'equal',
        x: { label: '$x_1$', limits: BOX },
        y: { label: '$x_2$', limits: BOX },
      })
    },
    [s, k, field, read, qx, qy, t, colourOf],
  )
  const builds = useMemo(
    () => Object.fromEntries(PANELS.map((p) => [p, buildFor(p)])) as Record<Panel, ReturnType<typeof buildFor>>,
    [buildFor],
  )
  const snap = (v: number) => Math.round(v * 10) / 10

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One sample, four summaries"
      caption={`A sample from omai's blob generator: three Gaussian groups centred at (−3, −1), (0, 2) and (3, −0.5) with standard deviations 0.7, 1 and 0.6, and no labels. Each panel fits one omai estimator. k-means (kMeans) places $k$ centres (crosses) and gives every point its nearest one. The kernel density estimate (gaussianKde) is shaded by log density; its kernel covariance is the bandwidth factor squared times the sample covariance. Principal components (pca) give the direction of largest variance (solid line) and the second axis (dashed, ±2 standard deviations). The Gaussian mixture (gaussianMixture, fitted by EM) has $k$ components drawn as 2-standard-deviation ellipses, coloured as the nearest k-means cluster. The ink diamond, with the purple drag handle on it, is a query point; drag it in any panel. At the start it sits at (0.5, −3.5), below the sample. k-means assigns it to cluster 3, at distance 3.96 from that centre; the mixture gives it to the broad component of cluster 1 with responsibility 0.97. Its log density, −11.3, is lower than that of every sample point (the lowest is −5.7), and it lies 3.68 from the first principal axis, which carries 75% of the variance. The groupings assign every point somewhere; the density and the distance from the principal axis flag it as unlike the sample.`}
      controls={
        <>
          <NumberField
            label="points $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={30}
            max={600}
            integer
            ladder={[60, 150, 600]}
          />
          <NumberField
            label="clusters and components $k$"
            value={k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={6}
            integer
            ladder={[2, 3, 4, 6]}
          />
          <NumberField
            label="bandwidth factor"
            value={bandwidth}
            onChange={(v) => set({ bandwidth: v })}
            min={0.1}
            max={1.5}
            log
            ladder={[0.15, 0.4, 1]}
          />
          <SeedInput value={seed} onChange={(v) => set({ seed: v })} />
        </>
      }
      readouts={[
        {
          label: 'k-means: cluster, distance to its centre',
          value: `${read.cluster + 1}, ${formatNumber(read.centreDistance)}`,
        },
        {
          label: 'mixture: component, responsibility',
          value: `${read.component + 1}, ${formatNumber(read.responsibility)}`,
        },
        {
          label: 'density: log density, share of sample below it',
          value: `${formatNumber(read.logDensity)}, ${formatNumber(read.lowerShare)}`,
        },
        {
          label: 'PCA: distance from first axis, its share of variance',
          value: `${formatNumber(Math.abs(read.pc2))}, ${formatNumber(s.pca.params.explainedVarianceRatio[0] ?? 0)}`,
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        {PANELS.map((panel) => (
          <ResponsiveChart
            key={panel}
            square
            build={builds[panel]}
            overlay={
              <DraggablePoints
                points={[[qx, qy]]}
                constrain={inBox(BOX, BOX)}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) set({ qx: snap(p[0]), qy: snap(p[1]) })
                }}
                colour={t.tab6}
                labels={['query point']}
              />
            }
          />
        ))}
      </div>
    </FigureFrame>
  )
}
