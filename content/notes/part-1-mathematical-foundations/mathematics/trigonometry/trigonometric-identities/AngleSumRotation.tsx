import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  onCircle,
  Readouts,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { arc, arrows, circle, tags, TAU, toDegrees, wrapPositive, type Vec } from '../_shared/geometry'

const UNIT = circle(1)
const VIEW: [number, number] = [-1.3, 1.3]
const deg = (a: number) => `${formatNumber(toDegrees(a))}°`
const snap = (a: number) => Math.round(wrapPositive(a) * 100) / 100

/**
 * The angle-sum formulas as a picture. Rotating the axes by α gives the unit vectors u = (cos α, sin α) and
 * v = (−sin α, cos α). The point at angle α + β is cos β along u plus sin β along v; reading off its x coordinate gives
 * cos(α + β) = cos α cos β − sin α sin β.
 */
export function AngleSumRotation() {
  const { values, set } = useParams({ alpha: 0.6, beta: 0.9 })
  const { alpha, beta } = values
  const tokens = useTokens()
  const ca = Math.cos(alpha)
  const sa = Math.sin(alpha)
  const cb = Math.cos(beta)
  const sb = Math.sin(beta)

  const g = useMemo(() => {
    const u: Vec = [ca, sa]
    const v: Vec = [-sa, ca]
    const mid: Vec = [cb * u[0], cb * u[1]]
    const tip: Vec = [mid[0] + sb * v[0], mid[1] + sb * v[1]]
    return { u, v, mid, tip, arcA: arc(0.25, 0, alpha, 48), arcB: arc(0.4, alpha, alpha + beta, 48) }
  }, [alpha, beta, ca, sa, cb, sb])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'unit circle', x: UNIT.x, y: UNIT.y, colour: tokens.muted },
            { name: 'α', x: g.arcA.x, y: g.arcA.y, colour: tokens.muted, width: 1.5 },
            { name: 'β', x: g.arcB.x, y: g.arcB.y, colour: tokens.fg, width: 1.5 },
            { name: 'cos β along u', x: [0, g.mid[0]], y: [0, g.mid[1]], colour: tokens.tab1, width: 5 },
            { name: 'sin β along v', x: [g.mid[0], g.tip[0]], y: [g.mid[1], g.tip[1]], colour: tokens.tab2, width: 4 },
            { name: 'cos(α + β)', x: [g.tip[0], g.tip[0]], y: [g.tip[1], 0], colour: tokens.muted, dash: 'dashed' },
          ]),
          ...arrows([
            { from: [0, 0], to: g.u, colour: tokens.tab0 },
            { from: [0, 0], to: g.v, colour: tokens.tab0 },
            { from: [0, 0], to: g.tip, colour: tokens.fg },
          ]),
          tags([g.u, g.v, g.tip], ['u', 'v', 'P(α + β)'], tokens.fg),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { label: 'x', limits: VIEW },
          y: { label: 'y', limits: VIEW },
        },
      ),
    [g, tokens],
  )

  const groups = [
    {
      title: 'angles',
      items: [
        { label: 'α', value: deg(alpha) },
        { label: 'β', value: deg(beta) },
        { label: 'α + β', value: deg(wrapPositive(alpha + beta)) },
      ],
    },
    {
      title: 'x coordinate',
      items: [
        { label: 'cos α cos β', value: formatNumber(ca * cb) },
        { label: '− sin α sin β', value: formatNumber(-sa * sb) },
        { label: 'cos(α + β)', value: formatNumber(Math.cos(alpha + beta)) },
      ],
    },
    {
      title: 'y coordinate',
      items: [
        { label: 'sin α cos β', value: formatNumber(sa * cb) },
        { label: 'cos α sin β', value: formatNumber(ca * sb) },
        { label: 'sin(α + β)', value: formatNumber(Math.sin(alpha + beta)) },
      ],
    },
  ]

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Angle sums from a rotated frame"
      caption="Drag the end of $u$ to set $\alpha$ and the amber end of the ink arrow to set $\beta$. The blue arrows $u$ and $v$ are the $x$ and $y$ axes rotated by $\alpha$. In that rotated frame the point at angle $\alpha + \beta$ has coordinates $(\cos\beta, \sin\beta)$, so it is reached by going $\cos\beta$ along $u$ (orange) and then $\sin\beta$ along $v$ (green). Adding the $x$ coordinates of the two legs gives $\cos(\alpha + \beta) = \cos\alpha\cos\beta - \sin\alpha\sin\beta$, and adding the $y$ coordinates gives $\sin(\alpha + \beta) = \sin\alpha\cos\beta + \cos\alpha\sin\beta$. The readouts list each term."
      controls={
        <>
          <NumberField
            label="α (rad)"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0}
            max={TAU}
            step={0.01}
          />
          <NumberField label="β (rad)" value={beta} onChange={(v) => set({ beta: v })} min={0} max={TAU} step={0.01} />
        </>
      }
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <>
              <DraggablePoints
                points={[[ca, sa]]}
                labels={['α']}
                colour={tokens.tab0}
                constrain={onCircle([0, 0], 1)}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p !== undefined) set({ alpha: snap(Math.atan2(p[1], p[0])) })
                }}
              />
              <DraggablePoints
                points={[g.tip]}
                labels={['β']}
                colour={tokens.tab3}
                constrain={onCircle([0, 0], 1)}
                onChange={(pts) => {
                  const q = pts[0]
                  if (q !== undefined) set({ beta: snap(Math.atan2(q[1], q[0]) - alpha) })
                }}
              />
            </>
          }
        />
      </div>
      <div className="mt-3 grid gap-3 sm:grid-cols-3">
        {groups.map((group) => (
          <div key={group.title}>
            <p className="mb-1 text-xs font-medium text-muted-foreground">{group.title}</p>
            <Readouts items={group.items} />
          </div>
        ))}
      </div>
    </FigureFrame>
  )
}
