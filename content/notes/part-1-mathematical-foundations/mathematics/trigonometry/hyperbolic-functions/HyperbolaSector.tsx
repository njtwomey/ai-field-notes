import { useCallback, useMemo } from 'react'
import { cartesian, lines, polygons } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  onPolyline,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { polygonArea } from 'omai-engine/numerics/geometry'
import { item } from 'omai-engine/tensor'
import { circle, grid, polygon, tags, type Vec } from '../_shared/geometry'

const T_MAX = 2
const U = grid(-2.1, 2.1, 241)
const BRANCH = { x: U.map(Math.cosh), y: U.map(Math.sinh) }
// The handle's track: the part of the branch with |t| ≤ T_MAX.
const TRACK = grid(-T_MAX, T_MAX, 401).map((u): Vec => [Math.cosh(u), Math.sinh(u)])
const ON_BRANCH = onPolyline(TRACK)
const UNIT = circle(1)

/**
 * The unit hyperbola x² − y² = 1 parametrised by (cosh t, sinh t). The shaded hyperbolic sector, between the x-axis,
 * the ray to the point and the hyperbola, has area t/2, as a circular sector of angle θ has area θ/2.
 */
export function HyperbolaSector() {
  const { values, set } = useParams({ t: 1 })
  const { t } = values
  const tokens = useTokens()
  const c = Math.cosh(t)
  const s = Math.sinh(t)
  const th = Math.tanh(t)

  const g = useMemo(() => {
    const edge: Vec[] = grid(0, t, 120).map((u) => [Math.cosh(u), Math.sinh(u)])
    const outline: Vec[] = [[0, 0], ...edge]
    return { outline, area: Math.abs(item(polygonArea(outline))) }
  }, [t])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          polygons([{ ...polygon(g.outline, tokens.tab0, 0.2), name: 'hyperbolic sector' }]),
          lines([
            { name: 'unit circle', x: UNIT.x, y: UNIT.y, colour: tokens.muted },
            { name: 'asymptotes y = ±x', x: [5, 0, 5], y: [5, 0, -5], colour: tokens.muted, dash: 'dashed' },
            { name: 'tangent line x = 1', x: [1, 1], y: [-5, 5], colour: tokens.muted },
            { name: 'x² − y² = 1', x: BRANCH.x, y: BRANCH.y, colour: tokens.fg },
            { name: 'ray', x: [0, c], y: [0, s], colour: tokens.fg, width: 1.5 },
            { name: 'cosh t', x: [0, c], y: [0, 0], colour: tokens.tab2, width: 4 },
            { name: 'sinh t', x: [c, c], y: [0, s], colour: tokens.tab3, width: 4 },
            { name: 'tanh t', x: [1, 1], y: [0, th], colour: tokens.tab1, width: 4 },
          ]),
          tags([[c, s]], ['(cosh t, sinh t)'], tokens.fg),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { label: 'x', limits: [-1.2, 4] },
          y: { label: 'y', limits: [-3.9, 3.9] },
        },
      ),
    [g, c, s, th, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The hyperbolic sector"
      caption="Drag the point along the right branch of the unit hyperbola $x^2 - y^2 = 1$. The point is $(\cosh t, \sinh t)$: the green segment is $\cosh t$ and the yellow segment is $\sinh t$. The shaded region between the $x$-axis, the ray to the point and the hyperbola has area $t/2$, computed in the readouts from the shaded polygon. On the unit circle (grey) a sector of angle $\theta$ also has area $\theta/2$, which is the sense in which $t$ is a hyperbolic angle. The ray meets the tangent line $x = 1$ at height $\tanh t$ (orange); as $t$ grows the ray approaches the asymptote $y = x$ (dashed), so $\tanh t$ approaches 1 but never reaches it."
      controls={
        <NumberField
          label="parameter t"
          value={t}
          onChange={(v) => set({ t: v })}
          min={-T_MAX}
          max={T_MAX}
          step={0.01}
        />
      }
      readouts={[
        { label: 't', value: formatNumber(t) },
        { label: 'shaded area', value: formatNumber(g.area) },
        { label: 't / 2', value: formatNumber(Math.abs(t) / 2) },
        { label: 'cosh t', value: formatNumber(c) },
        { label: 'sinh t', value: formatNumber(s) },
        { label: 'tanh t', value: formatNumber(th) },
        { label: 'cosh²t − sinh²t', value: formatNumber(c * c - s * s) },
      ]}
    >
      <div className="mx-auto w-full max-w-md">
        <ResponsiveChart
          aspect={5.2 / 7.8}
          build={build}
          overlay={
            <DraggablePoints
              points={[[c, s]]}
              labels={['(cosh t, sinh t)']}
              colour={tokens.tab4}
              constrain={ON_BRANCH}
              onChange={(pts) => {
                const p = pts[0]
                if (p !== undefined)
                  set({ t: Math.max(-T_MAX, Math.min(T_MAX, Math.round(Math.asinh(p[1]) * 100) / 100)) })
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
