import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points as pointLayer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggablePoints, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { dbscan } from 'omai-engine/cluster'
import { Generator } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
import { moons, type Point } from '../../_shared/datasets'
import { clusterSeries } from '../../_shared/groups'

/** Two moons plus a sprinkling of uniform background noise. */
function data(): Point[] {
  const { points } = moons(160, 0.07, 7)
  const r = new Generator(21)
  const noise: Point[] = Array.from({ length: 14 }, () => [
    -1.3 + 3.6 * item(r.uniform([])),
    -0.9 + 2.3 * item(r.uniform([])),
  ])
  return [...points, ...noise]
}

const CIRCLE = Array.from({ length: 65 }, (_, i) => (2 * Math.PI * i) / 64)
const X_RANGE: [number, number] = [-1.5, 2.5]
const Y_RANGE: [number, number] = [-1, 1.5]

export function DbscanExplorer() {
  const t = useTokens()
  const points = useMemo(() => data(), [])
  const { values, set } = useParams({ eps: 0.25, minPts: 5 })
  const { eps, minPts } = values
  const [probe, setProbe] = useState<[number, number]>([0.5, 0.35])
  // DBSCAN with min_samples counting the point itself, as in the caption.
  const result = useMemo(() => {
    const { labels, roles } = dbscan.with({ eps, minSamples: minPts }).fit({ x: points }, { explain: false }).params
    return { labels, roles, clusters: new Set(labels.filter((l) => l >= 0)).size }
  }, [points, eps, minPts])

  const coreCount = result.roles.filter((r) => r === 'core').length
  const noiseCount = result.labels.filter((l) => l < 0).length
  const inBall = points.filter((p) => (p[0] - probe[0]) ** 2 + (p[1] - probe[1]) ** 2 <= eps ** 2).length

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          pointLayer(clusterSeries(t, points, Array.from(result.labels), 'noise')),
          lines([
            {
              name: '$\\varepsilon$-ball',
              x: CIRCLE.map((a) => probe[0] + eps * Math.cos(a)),
              y: CIRCLE.map((a) => probe[1] + eps * Math.sin(a)),
              colour: t.fg,
              width: 2,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: X_RANGE },
          y: { label: '$x_2$', limits: Y_RANGE },
        },
      ),
    [points, result, probe, eps, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="DBSCAN on two moons with background noise"
      caption="A point is a core point when its $\varepsilon$-ball holds at least minPts points, itself included. Clusters are the core points linked through overlapping balls, plus the border points they reach; everything else is noise. Points are coloured by cluster, with noise in grey. Drag the purple centre of the dashed ink $\varepsilon$-ball to count the points around any location. Too small an $\varepsilon$ breaks the moons into fragments and labels most points noise; too large an $\varepsilon$ merges the moons."
      controls={
        <>
          <NumberField
            label="$\varepsilon$ (neighbourhood radius)"
            value={eps}
            onChange={(v) => set({ eps: v })}
            min={0.05}
            max={0.6}
            step={0.01}
          />
          <NumberField
            label="minPts"
            value={minPts}
            onChange={(v) => set({ minPts: v })}
            min={2}
            max={15}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'clusters', value: String(result.clusters) },
        { label: 'core points', value: String(coreCount) },
        { label: 'border points', value: String(points.length - coreCount - noiseCount) },
        { label: 'noise', value: String(noiseCount) },
        { label: 'points in the ε-ball', value: `${inBall} (ε = ${formatNumber(eps)})` },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggablePoints
            points={[probe]}
            place
            colour={t.tab6}
            labels={['ε-ball centre']}
            onChange={(pts) => {
              const p = pts[0]
              if (p) setProbe([p[0], p[1]])
            }}
          />
        }
      />
    </FigureFrame>
  )
}
