import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, polygons } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  NumberField,
  onCircle,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'

const H_MIN = 0.05
const H_MAX = 1.1
const TANGENT_LINE = { x: [1, 1], y: [-0.2, 2.1] }
const CIRCLE_T = toFlat(linspace(0, 2 * Math.PI, 241))
const CIRCLE = { x: CIRCLE_T.map(Math.cos), y: CIRCLE_T.map(Math.sin) }
const HS = toFlat(linspace(0.001, H_MAX, 281))
const RATIO = HS.map((h) => Math.sin(h) / h)
const LOWER = HS.map(Math.cos)
const ONE = HS.map(() => 1)

/**
 * The squeeze behind sin h / h → 1. For 0 < h < π/2 the triangle OAP lies inside the sector OAP, which lies inside the
 * triangle OAT, so ½ sin h ≤ ½ h ≤ ½ tan h, and dividing by ½ sin h traps sin h / h between cos h and 1.
 */
export function SqueezeLimit() {
  const { values, set } = useParams({ h: 0.9 })
  const tokens = useTokens()
  const { h } = values
  const c = Math.cos(h)
  const s = Math.sin(h)
  const t = Math.tan(h)
  const setH = (v: number) => set({ h: Math.min(H_MAX, Math.max(H_MIN, Math.round(v * 100) / 100)) })

  const areas = useMemo(() => {
    const arc = toFlat(linspace(0, h, 64)).map((u): [number, number] => [Math.cos(u), Math.sin(u)])
    return polygons([
      {
        points: [
          [0, 0],
          [1, 0],
          [1, t],
        ],
        colour: tokens.tab2,
        opacity: 0.18,
        edges: false,
      },
      { points: [[0, 0], ...arc], colour: tokens.tab1, opacity: 0.3, edges: false },
      {
        points: [
          [0, 0],
          [1, 0],
          [c, s],
        ],
        colour: tokens.tab0,
        opacity: 0.45,
        edges: false,
      },
    ])
  }, [h, c, s, t, tokens])

  const buildAreas = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          areas,
          lines([
            { x: CIRCLE.x, y: CIRCLE.y, colour: tokens.muted },
            { x: TANGENT_LINE.x, y: TANGENT_LINE.y, colour: tokens.muted, dash: 'dashed' },
            { x: [0, 1, 1, 0, c], y: [0, 0, t, 0, s], colour: tokens.fg, width: 1 },
          ]),
        ],
        {
          figure: fig,
          title: 'three nested areas',
          x: { label: 'x', limits: [-0.2, 1.25] },
          y: { label: 'y', limits: [-0.2, 2.1] },
          aspect: 'equal',
          legend: false,
        },
      ),
    [areas, c, s, t, tokens],
  )
  const buildSqueeze = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '1', x: HS, y: ONE, colour: tokens.muted, dash: 'dashed' },
            { name: 'sin h / h', x: HS, y: RATIO, colour: tokens.tab1 },
            { name: 'cos h', x: HS, y: LOWER, colour: tokens.tab0 },
          ]),
          points([{ name: 'at h', x: [h, h], y: [s / h, c], colour: tokens.fg, size: 7 }]),
        ],
        {
          figure: fig,
          title: 'the squeeze',
          x: { label: 'h (rad)', limits: [0, H_MAX] },
          y: { label: 'value', limits: [0, 1.1] },
        },
      ),
    [h, s, c, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Squeezing $\sin h / h$"
      caption="Drag the point $P = (\cos h, \sin h)$ along the unit circle, or the line $h$ on the right. $A = (1, 0)$, and $T = (1, \tan h)$ is where the ray $OP$ meets the tangent line $x = 1$. Three nested regions share the vertex $O$: the triangle $OAP$ (blue, area $\tfrac12 \sin h$), the sector $OAP$ (orange, area $\tfrac12 h$, because the angle is in radians) and the triangle $OAT$ (green, area $\tfrac12 \tan h$). Their areas are in increasing order for every $h$ in $(0, \pi/2)$. Dividing by $\tfrac12 \sin h$ and taking reciprocals gives $\cos h \le \sin h / h \le 1$, drawn on the right. As $h \to 0$ the lower bound $\cos h$ rises to 1, so $\sin h / h$ is squeezed to 1."
      controls={
        <NumberField
          label="angle h (rad)"
          value={h}
          onChange={(v) => set({ h: v })}
          min={H_MIN}
          max={H_MAX}
          step={0.01}
        />
      }
      readouts={[
        { label: '½ sin h (triangle OAP)', value: formatNumber(s / 2) },
        { label: '½ h (sector)', value: formatNumber(h / 2) },
        { label: '½ tan h (triangle OAT)', value: formatNumber(t / 2) },
        { label: 'cos h', value: formatNumber(c) },
        { label: 'sin h / h', value: formatNumber(s / h) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          square
          build={buildAreas}
          overlay={
            <DraggablePoints
              points={[[c, s]]}
              labels={['P']}
              colour={tokens.tab3}
              constrain={onCircle([0, 0], 1)}
              onChange={(pts) => {
                const p = pts[0]
                if (p !== undefined) setH(Math.atan2(p[1], p[0]))
              }}
            />
          }
        />
        <ResponsiveChart
          square
          build={buildSqueeze}
          overlay={
            <DraggableLine
              colour={tokens.tab3}
              axis="x"
              value={h}
              onChange={setH}
              min={H_MIN}
              max={H_MAX}
              step={0.01}
              label="h"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
