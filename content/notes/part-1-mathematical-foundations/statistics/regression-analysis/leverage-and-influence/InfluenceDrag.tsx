import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggablePoints, FigureFrame, inBox, ResponsiveChart, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { olsInfluence } from 'omai-engine/linear'
import { lstsq } from 'omai-engine/numerics/linalg'
import { toFlat } from 'omai-engine/tensor'

type Vec2 = [number, number]

const BASE_X = [1, 2, 3, 4, 5, 6, 7, 8]
const BASE_Y = [3.1, 3.9, 6.8, 6.2, 9.5, 10.1, 13.4, 12.9]
const X_RANGE: [number, number] = [0, 20]
const Y_RANGE: [number, number] = [-5, 35]

/** The least-squares line through the points. */
function fit(x: number[], y: number[]) {
  const [slope = 0, intercept = 0] = toFlat(
    lstsq(
      x.map((v) => [v, 1]),
      y,
    ),
  )
  return { slope, intercept }
}

const BASE_FIT = fit(BASE_X, BASE_Y)

/**
 * Eight fixed points and one movable point. Leverage h depends only on the point's x; Cook's distance combines h with
 * the point's residual and equals the scaled shift in all fitted values when the point is deleted.
 */
export function InfluenceDrag() {
  const tokens = useTokens()
  const [pt, setPt] = useState<Vec2>([16, 14])

  const r = useMemo(() => {
    const x = [...BASE_X, pt[0]]
    const y = [...BASE_Y, pt[1]]
    const last = x.length - 1
    const f = fit(x, y)
    // The movable point's influence measures (statsmodels' OLSInfluence); DFBETAS column 0 is the slope.
    const influence = olsInfluence({ x: x.map((v) => [v]), y })
    const h = influence.leverage[last] ?? NaN
    const tExt = influence.external[last] ?? NaN
    const cook = influence.cooksDistance[last] ?? NaN
    const dfbetas = toFlat(influence.dfbetas)[last * 2] ?? NaN
    const line = (a: number, b: number) => X_RANGE.map((xv) => a + b * xv)
    return { h, tExt, cook, dfbetas, slope: f.slope, withIt: line(f.intercept, f.slope) }
  }, [pt])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'fit with the movable point', x: X_RANGE, y: r.withIt, colour: tokens.tab1 },
            {
              name: 'fit without it',
              x: X_RANGE,
              y: X_RANGE.map((xv) => BASE_FIT.intercept + BASE_FIT.slope * xv),
              colour: tokens.muted,
              dash: 'dashed',
            },
          ]),
          points([
            { name: 'fixed points', x: BASE_X, y: BASE_Y, colour: tokens.tab0 },
            { name: 'movable point', x: [pt[0]], y: [pt[1]], colour: tokens.fg, size: 9 },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: X_RANGE }, y: { label: 'y', limits: Y_RANGE } },
      ),
    [r, pt, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Leverage, outliers and influence"
      caption="Drag the green point anywhere on the plot. Its leverage $h$ depends only on how far its $x$ lies from the mean of $x$. A high-leverage point on the line of the other points changes nothing (Cook's distance near 0). The same point moved off the line drags the fit toward it (Cook's distance far above 1). A point near the centre with a large residual is an outlier but moves the slope little."
      readouts={[
        { label: 'leverage h', value: formatNumber(r.h) },
        { label: 'studentised residual', value: formatNumber(r.tExt) },
        { label: "Cook's distance", value: formatNumber(r.cook) },
        { label: 'DFBETAS (slope)', value: formatNumber(r.dfbetas) },
        { label: 'slope with / without', value: `${formatNumber(r.slope)} / ${formatNumber(BASE_FIT.slope)}` },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 320}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggablePoints
            points={[pt]}
            constrain={inBox(X_RANGE, Y_RANGE)}
            onChange={(pts) => {
              const p = pts[0]
              if (p) setPt([p[0], p[1]])
            }}
            colour={tokens.tab2}
            labels={['movable point']}
          />
        }
      />
    </FigureFrame>
  )
}
