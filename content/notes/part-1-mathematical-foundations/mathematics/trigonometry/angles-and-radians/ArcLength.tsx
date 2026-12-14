import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, polygons } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  onCircle,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { arc, circle, sector, tags, TAU, toDegrees, wrapPositive, type Vec } from '../_shared/geometry'

const VIEW: [number, number] = [-2.3, 2.3]
const UNIT = circle(1)
const MARKS = [1, 2, 3, 4, 5, 6]
const snap = (v: number) => Math.round(v * 100) / 100

/**
 * An angle θ cuts an arc of length rθ from a circle of radius r. The radian marks along the circle show that a full
 * turn holds a little over six radians, 2π.
 */
export function ArcLength() {
  const { values, set } = useParams({ theta: 2, r: 1.5 })
  const { theta, r } = values
  const tokens = useTokens()
  const p = useMemo((): Vec => [r * Math.cos(theta), r * Math.sin(theta)], [r, theta])

  const ring = useMemo(() => circle(r), [r])
  const marks = useMemo(
    () => ({
      x: MARKS.map((k) => r * Math.cos(k)),
      y: MARKS.map((k) => r * Math.sin(k)),
      labels: MARKS.map((k) => `${k}`),
    }),
    [r],
  )
  const path = useMemo(() => arc(r, 0, theta, 128), [r, theta])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          polygons([{ ...sector(r, 0, theta, tokens.tab0, 0.15), name: 'sector ½r²θ' }]),
          lines([
            { name: 'unit circle', x: UNIT.x, y: UNIT.y, colour: tokens.muted, dash: 'dashed', width: 1.5 },
            { name: 'circle of radius r', x: ring.x, y: ring.y, colour: tokens.muted, width: 1.5 },
            { name: 'rays', x: [r, 0, p[0]], y: [0, 0, p[1]], colour: tokens.fg, width: 1.5 },
            { name: 'arc s = rθ', x: path.x, y: path.y, colour: tokens.tab0, width: 4 },
          ]),
          points([
            {
              name: 'one radian apart',
              x: marks.x,
              y: marks.y,
              labels: marks.labels,
              colour: tokens.muted,
              size: 6,
            },
          ]),
          tags([p], ['θ'], tokens.fg),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x', limits: VIEW }, y: { label: 'y', limits: VIEW } },
      ),
    [r, theta, ring, path, marks, p, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="An angle is an arc divided by a radius"
      caption="Drag the point around the circle, or change the radius. The coloured arc has length $s = r\theta$ and the shaded sector has area $\tfrac12 r^2 \theta$. Changing $r$ scales the arc and the sector but leaves $\theta = s/r$ unchanged, which is why the radian measures the angle alone. The numbered ticks sit one radius of arc apart: six fit in a full turn with 0.283 left over, because a full turn is $2\pi \approx 6.283$ radians. The dashed circle is the unit circle, on which arc length and angle are the same number."
      controls={
        <>
          <NumberField
            label="angle θ (rad)"
            value={theta}
            onChange={(v) => set({ theta: v })}
            min={0}
            max={TAU}
            step={0.01}
          />
          <NumberField label="radius r" value={r} onChange={(v) => set({ r: v })} min={0.5} max={2} step={0.05} />
        </>
      }
      readouts={[
        { label: 'θ (radians)', value: formatNumber(theta) },
        { label: 'θ (degrees)', value: `${formatNumber(toDegrees(theta))}°` },
        { label: 'θ (turns)', value: formatNumber(theta / TAU) },
        { label: 'arc length s = rθ', value: formatNumber(r * theta) },
        { label: 'sector area ½r²θ', value: formatNumber(0.5 * r * r * theta) },
      ]}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[p]}
              labels={['θ']}
              colour={tokens.tab1}
              constrain={onCircle([0, 0], r)}
              onChange={(pts) => {
                const q = pts[0]
                if (q !== undefined) set({ theta: snap(wrapPositive(Math.atan2(q[1], q[0]))) })
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
