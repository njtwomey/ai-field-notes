import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  onGrid,
  Readouts,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { arc, arrows, circle, tags, toDegrees, wrapSigned } from '../_shared/geometry'

const R = 3
const UNIT = circle(1)
const deg = (a: number) => `${formatNumber(toDegrees(a))}°`
const RULE = chain(onGrid(0.05), inBox([-R, R], [-R, R]))
const round = (v: number) => Number(v.toFixed(2))

/**
 * Multiplying complex numbers in polar form: with z = r e^{iα} and w = s e^{iβ}, the product is zw = rs e^{i(α + β)}.
 * Moduli multiply and arguments add.
 */
export function ComplexMultiplication() {
  const { values, set } = useParams({ zr: 1.2, zi: 0.6, wr: 0.4, wi: 1.1 })
  const { zr, zi, wr, wi } = values
  const tokens = useTokens()

  const g = useMemo(() => {
    const pr = zr * wr - zi * wi
    const pi = zr * wi + zi * wr
    const a = Math.atan2(zi, zr)
    const b = Math.atan2(wi, wr)
    return { pr, pi, a, b, arcA: arc(0.35, 0, a, 48), arcB: arc(0.5, a, a + b, 48) }
  }, [zr, zi, wr, wi])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'unit circle', x: UNIT.x, y: UNIT.y, colour: tokens.muted, dash: 'dashed' },
            { name: 'arg z', x: g.arcA.x, y: g.arcA.y, colour: tokens.tab0 },
            { name: 'arg w', x: g.arcB.x, y: g.arcB.y, colour: tokens.tab1 },
          ]),
          ...arrows([
            { from: [0, 0], to: [zr, zi], colour: tokens.tab0 },
            { from: [0, 0], to: [wr, wi], colour: tokens.tab1 },
            { from: [0, 0], to: [g.pr, g.pi], colour: tokens.fg },
          ]),
          tags(
            [
              [zr, zi],
              [wr, wi],
              [g.pr, g.pi],
            ],
            ['z', 'w', 'zw'],
            tokens.fg,
          ),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { label: 'real part', limits: [-R, R] },
          y: { label: 'imaginary part', limits: [-R, R] },
        },
      ),
    [g, zr, zi, wr, wi, tokens],
  )

  const groups = [
    {
      title: 'moduli',
      items: [
        { label: '|z|', value: formatNumber(Math.hypot(zr, zi)) },
        { label: '|w|', value: formatNumber(Math.hypot(wr, wi)) },
        { label: '|z| |w|', value: formatNumber(Math.hypot(zr, zi) * Math.hypot(wr, wi)) },
        { label: '|zw|', value: formatNumber(Math.hypot(g.pr, g.pi)) },
      ],
    },
    {
      title: 'arguments',
      items: [
        { label: 'arg z', value: deg(g.a) },
        { label: 'arg w', value: deg(g.b) },
        { label: 'arg z + arg w (wrapped)', value: deg(wrapSigned(g.a + g.b)) },
        { label: 'arg zw', value: deg(Math.atan2(g.pi, g.pr)) },
      ],
    },
  ]

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Multiplication rotates and scales"
      caption="Drag the tips of $z$ (blue) and $w$ (orange). The ink arrow is the product $zw$. Its length is $|z|\,|w|$ and its angle is $\arg z + \arg w$: the inner arc is $\arg z$, and the outer arc continues from it by $\arg w$ to reach the product. Put $w$ on the unit circle and multiplication by $w$ is a pure rotation; put it on the positive real axis and it is a pure scaling. With $w = i$, the product is $z$ turned a quarter turn anticlockwise."
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <>
              <DraggablePoints
                points={[[zr, zi]]}
                labels={['z']}
                colour={tokens.tab0}
                constrain={RULE}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p !== undefined) set({ zr: round(p[0]), zi: round(p[1]) })
                }}
              />
              <DraggablePoints
                points={[[wr, wi]]}
                labels={['w']}
                colour={tokens.tab1}
                constrain={RULE}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p !== undefined) set({ wr: round(p[0]), wi: round(p[1]) })
                }}
              />
            </>
          }
        />
      </div>
      <div className="mt-3 grid gap-3 sm:grid-cols-2">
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
