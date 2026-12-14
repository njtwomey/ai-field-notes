import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggablePoints, FigureFrame, onCircle, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  type Arrow,
  arc,
  arrows,
  circle,
  tags,
  toDegrees,
  wrapPositive,
  wrapSigned,
  type Vec,
} from '../_shared/geometry'

const VIEW: [number, number] = [-1.4, 1.4]
const UNIT = circle(1)
const deg = (a: number) => `${formatNumber(toDegrees(a))}°`
const snap = (a: number) => Math.round(wrapPositive(a) * 100) / 100

/**
 * Two headings stored as angles in [0, 2π). Their arithmetic mean can point the wrong way when they straddle 0; the
 * mean of the two unit vectors, converted back to an angle, does not.
 */
export function AngleAverage() {
  const { values, set } = useParams({ a: 5.93, b: 0.52 })
  const { a, b } = values
  const tokens = useTokens()

  const r = useMemo(() => {
    const naive = (a + b) / 2
    const sx = Math.cos(a) + Math.cos(b)
    const sy = Math.sin(a) + Math.sin(b)
    const resultant = Math.hypot(sx, sy) / 2
    const circular = resultant > 1e-9 ? wrapPositive(Math.atan2(sy, sx)) : NaN
    const diff = wrapSigned(b - a)
    // The short way round from a to b, at radius 0.35.
    const between = arc(0.35, a, a + diff, 48)
    return { naive, circular, resultant, diff, between }
  }, [a, b])

  const build = useCallback(
    (fig: Figure) => {
      const pa: Vec = [Math.cos(a), Math.sin(a)]
      const pb: Vec = [Math.cos(b), Math.sin(b)]
      const pn: Vec = [1.2 * Math.cos(r.naive), 1.2 * Math.sin(r.naive)]
      const list: Arrow[] = [
        { from: [0, 0], to: pa, colour: tokens.tab0 },
        { from: [0, 0], to: pb, colour: tokens.tab1 },
        { from: [0, 0], to: pn, colour: tokens.muted },
      ]
      const tips: Vec[] = [pa, pb, pn]
      const names = ['a', 'b', '(a + b)/2']
      if (Number.isFinite(r.circular)) {
        const pc: Vec = [1.2 * Math.cos(r.circular), 1.2 * Math.sin(r.circular)]
        list.push({ from: [0, 0], to: pc, colour: tokens.fg })
        tips.push(pc)
        names.push('circular mean')
      }
      return cartesian(
        [
          lines([
            { name: 'unit circle', x: UNIT.x, y: UNIT.y, colour: tokens.muted },
            { name: 'b − a', x: r.between.x, y: r.between.y, colour: tokens.tab2, width: 3 },
          ]),
          ...arrows(list),
          tags(tips, names, tokens.fg),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { label: 'x', limits: VIEW },
          y: { label: 'y', limits: VIEW },
        },
      )
    },
    [a, b, r, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Averaging angles"
      caption="Drag the two headings $a$ and $b$ around the circle. Each is stored as an angle in $[0^\circ, 360^\circ)$. The grey arrow is the arithmetic mean of the two stored numbers; the ink arrow is the circular mean, the direction of the average of the two unit vectors. At the start, $a \approx 340^\circ$ and $b \approx 30^\circ$ are $50^\circ$ apart across $0^\circ$: the circular mean is about $5^\circ$ and the arithmetic mean about $185^\circ$, pointing the opposite way. The short arc marks the wrapped difference $b - a$ in $(-180^\circ, 180^\circ]$."
      readouts={[
        { label: 'a', value: deg(a) },
        { label: 'b', value: deg(b) },
        { label: 'wrapped difference b − a', value: deg(r.diff) },
        { label: 'arithmetic mean', value: deg(r.naive) },
        {
          label: 'circular mean',
          value: Number.isFinite(r.circular) ? deg(r.circular) : 'undefined (opposite headings)',
        },
        { label: 'length of mean vector', value: formatNumber(r.resultant) },
      ]}
    >
      <div className="mx-auto w-full max-w-md">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <>
              <DraggablePoints
                points={[[Math.cos(a), Math.sin(a)]]}
                labels={['a']}
                colour={tokens.tab0}
                constrain={onCircle([0, 0], 1)}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p !== undefined) set({ a: snap(Math.atan2(p[1], p[0])) })
                }}
              />
              <DraggablePoints
                points={[[Math.cos(b), Math.sin(b)]]}
                labels={['b']}
                colour={tokens.tab1}
                constrain={onCircle([0, 0], 1)}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p !== undefined) set({ b: snap(Math.atan2(p[1], p[0])) })
                }}
              />
            </>
          }
        />
      </div>
    </FigureFrame>
  )
}
