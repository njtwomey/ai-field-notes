import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, contours, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggablePoints, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { centredMoons, gridField, nearestOfClass, predictionGrid } from '../_shared/figure-helpers'
import { pairLengths, rhoPathDistances, rhoPathExtend, rhoPathNodes } from '../_shared/methods'

const NX = 41
const NY = 31
const X_RANGE: [number, number] = [-1.8, 1.8]
const Y_RANGE: [number, number] = [-1.3, 1.3]
const GRID = predictionGrid(X_RANGE, Y_RANGE, NX, NY)
const START: [[number, number], [number, number]] = [
  [-1.5, -0.25],
  [1.5, 0.25],
]

/**
 * The ρ-path distance on two moons with one labelled point per class: the nearest labelled point under the
 * distance, and the cheapest paths from a probe point to each labelled point.
 */
export function DensityPathDistance() {
  const { values: state, set } = useParams({ rho: 8, noise: 0.1, seed: 3 })
  const { rho, noise, seed } = state
  const t = useTokens()
  const [anchors, setAnchors] = useState(START)
  const [probe, setProbe] = useState<[number, number]>([0.5, -0.25])

  const data = useMemo(() => centredMoons(seed, noise), [seed, noise])
  const labelled = useMemo(() => [0, 1].map((c) => nearestOfClass(data, c, anchors[c])), [data, anchors])
  // The edge lengths do not depend on ρ: compute them once per data set.
  const lengths = useMemo(() => pairLengths(data.rows), [data])

  const result = useMemo(() => rhoPathDistances(lengths, labelled, rho), [lengths, labelled, rho])
  const field = useMemo(() => {
    const ext = rhoPathExtend(data.rows, GRID.rows, result)
    const rel = ext.distances[0].map((d0, q) => {
      const d1 = ext.distances[1][q]
      return (d0 - d1) / (d0 + d1)
    })
    return gridField(rel, NX, NY)
  }, [data, result])

  const accuracy = useMemo(() => {
    let right = 0
    let count = 0
    data.rows.forEach((_, i) => {
      if (labelled.includes(i)) return
      count++
      const c = result.distances[0][i] <= result.distances[1][i] ? 0 : 1
      if (c === data.y[i]) right++
    })
    return right / count
  }, [data, labelled, result])

  const probePaths = useMemo(() => {
    const ext = rhoPathExtend(data.rows, [probe], result)
    return [0, 1].map((s) => {
      const nodes = rhoPathNodes(result, s, ext.entry[s][0])
      const pts = [...nodes.map((v) => data.rows[v]), probe]
      return { distance: ext.distances[s][0], x: pts.map((p) => p[0]), y: pts.map((p) => p[1]) }
    })
  }, [data, probe, result])

  const surface = useMemo(
    () => [
      heatmap(field, {
        x: GRID.gx,
        y: GRID.gy,
        ramp: [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
        centre: 0,
        range: [-1, 1],
        label: '$(D_0 - D_1)/(D_0 + D_1)$',
        opacity: 0.45,
      }),
      contours(field, { x: GRID.gx, y: GRID.gy, levels: [0], colour: t.fg, labels: false, width: 1.5 }),
    ],
    [field, t.mode, t.fg],
  )
  const slots = useMemo(() => [t.tab0, t.tab1], [t])
  const build = useCallback(
    (f: Figure) => {
      const byClass = [0, 1].map((c) =>
        data.rows.map((_, i) => i).filter((i) => data.y[i] === c && !labelled.includes(i)),
      )
      return cartesian(
        [
          ...surface,
          points(
            byClass
              .map((rows, c) => ({
                name: `class ${c}, unlabelled`,
                x: rows.map((i) => data.rows[i][0]),
                y: rows.map((i) => data.rows[i][1]),
                colour: slots[c],
                size: 4,
                opacity: 0.6,
              }))
              .filter((s) => s.x.length > 0),
          ),
          lines(
            probePaths
              .map((p, s) => ({ name: `cheapest path to label ${s}`, x: p.x, y: p.y, colour: slots[s], width: 2 }))
              .filter((p) => p.x.length > 1),
          ),
          points(
            labelled.map((i, c) => ({
              name: `class ${c}, labelled`,
              x: [data.rows[i][0]],
              y: [data.rows[i][1]],
              colour: slots[c],
              size: 12,
              outline: true,
            })),
          ),
        ],
        { figure: f, aspect: 'equal', x: { label: '$x_1$', limits: X_RANGE }, y: { label: '$x_2$', limits: Y_RANGE } },
      )
    },
    [surface, data, labelled, probePaths, slots],
  )
  const winner = probePaths[0].distance <= probePaths[1].distance ? 0 : 1

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A density-sensitive distance on two moons"
      caption="Two hundred points with one labelled point per class (large markers). Every point is classified by its nearest labelled point under the $\rho$-path distance on the full graph of the points: an edge of length $d$ costs $e^{\rho d} - 1$ and the distance is $\ln(1 + \text{cheapest path cost})/\rho$. The shading is $(D_0 - D_1)/(D_0 + D_1)$, with $D_0$ and $D_1$ the distances to the two labelled points, and the boundary in ink. Drag either labelled point (it snaps to the nearest point of its class) or the probe (the green handle): the coloured polylines are the probe's cheapest paths to the two labelled points. At $\rho = 0$ the distance is Euclidean, the paths are straight lines, and the boundary is the perpendicular bisector of the labels. As $\rho$ grows, long edges become expensive, the paths hop along each moon, and the boundary moves into the gap between the moons. With noise near 0.3 the moons touch, short edges cross between them, and no $\rho$ separates them."
      controls={
        <>
          <NumberField
            label="softening $\rho$"
            value={rho}
            onChange={(v) => set({ rho: v })}
            min={0}
            max={20}
            step={0.5}
          />
          <NumberField
            label="noise sd"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.4}
            step={0.01}
            ladder={[0.05, 0.1, 0.2, 0.3]}
          />
          <NumberField
            label="data seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'unlabelled accuracy', value: formatNumber(accuracy) },
        { label: 'probe: $D$ to label 0', value: formatNumber(probePaths[0].distance) },
        { label: 'probe: $D$ to label 1', value: formatNumber(probePaths[1].distance) },
        { label: 'probe classified as', value: `class ${winner}` },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 380}
        narrowAspect={1.2}
        build={build}
        overlay={
          <>
            {labelled.map((i, c) => (
              <DraggablePoints
                key={c}
                points={[[data.rows[i][0], data.rows[i][1]]]}
                labels={[`label ${c}`]}
                colour={slots[c]}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) setAnchors((a) => (c === 0 ? [[p[0], p[1]], a[1]] : [a[0], [p[0], p[1]]]))
                }}
              />
            ))}
            <DraggablePoints
              points={[probe]}
              labels={['probe']}
              colour={t.tab2}
              onChange={(pts) => {
                const p = pts[0]
                if (p) setProbe([p[0], p[1]])
              }}
            />
          </>
        }
      />
    </FigureFrame>
  )
}
