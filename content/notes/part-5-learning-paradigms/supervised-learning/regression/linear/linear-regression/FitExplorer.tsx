import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  alongAxis,
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { lstsq } from 'omai-engine/numerics/linalg'
import { Generator } from 'omai-engine/random'
import { linspace, toFlat } from 'omai-engine/tensor'

const TRUE_SLOPE = 1.5
const TRUE_INTERCEPT = -0.5
/** x position of the slope handle. The intercept handle sits at x = 0. */
const SLOPE_AT = 2

/** The least-squares line through (xᵢ, yᵢ): omai's lstsq on the design matrix [xᵢ, 1]. */
function olsFit(x: number[], y: number[]) {
  const [slope, intercept] = toFlat(
    lstsq(
      x.map((xi) => [xi, 1]),
      y,
    ),
  )
  return { slope, intercept }
}

const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length

/** Snap to the fields' step of 0.05, inside the fields' bounds. */
const snap = (v: number, lo: number, hi: number) =>
  Number((Math.round(Math.min(hi, Math.max(lo, v)) / 0.05) * 0.05).toFixed(2))

export function FitExplorer() {
  const t = useTokens()
  const { values: state, set } = useParams({
    slopeParam: 0.5,
    interceptParam: 0.5,
    noise: 0.8,
    n: 40,
    showOls: true as boolean,
  })
  const slope = state.slopeParam
  const intercept = state.interceptParam

  const data = useMemo(() => {
    const r = new Generator(7)
    const x = Array.from(r.uniform([state.n], -3, 3).data)
    const eps = r.normal([state.n]).data
    return { x, y: x.map((xi, i) => TRUE_SLOPE * xi + TRUE_INTERCEPT + state.noise * eps[i]) }
  }, [state.n, state.noise])

  const ols = useMemo(() => olsFit(data.x, data.y), [data])
  const mse = (m: number, c: number) => mean(data.x.map((xi, i) => (data.y[i] - (m * xi + c)) ** 2))
  const grid = toFlat(linspace(-3, 3, 2))
  // Two points on the line: (0, b) moves the intercept, (2, 2m + b) turns the line about the intercept.

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'your line', x: grid, y: grid.map((g) => slope * g + intercept), colour: t.tab1 },
            ...(state.showOls
              ? [
                  {
                    name: 'least squares',
                    x: grid,
                    y: grid.map((g) => ols.slope * g + ols.intercept),
                    colour: t.tab2,
                    dash: 'dashed' as const,
                  },
                ]
              : []),
            // Residuals as thin muted segments, one curve broken by NaN.
            {
              x: data.x.flatMap((xi) => [xi, xi, NaN]),
              y: data.x.flatMap((xi, i) => [data.y[i], slope * xi + intercept, NaN]),
              colour: t.muted,
              width: 1,
            },
          ]),
          points([{ name: 'data', x: data.x, y: data.y, colour: t.tab0 }]),
          points([
            {
              x: [0, SLOPE_AT],
              y: [intercept, SLOPE_AT * slope + intercept],
              symbol: 'none',
              labels: ['intercept', 'slope'],
              labelOffset: [8, -10],
              labelColour: t.fg,
            },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [-3, 3] }, y: { label: 'y', limits: [-9, 6] } },
      ),
    [grid, slope, intercept, state.showOls, ols, data, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Fit a line by hand"
      caption="Move the slope and intercept with the sliders, or drag the two dots on the line: the dot at x = 0 sets the intercept, the other turns the line. The grey segments are residuals. Least squares minimises the mean of their squared lengths."
      controls={
        <>
          <NumberField
            label="slope"
            value={slope}
            onChange={(v) => set({ slopeParam: v })}
            min={-2}
            max={3}
            step={0.05}
            slider={false}
          />
          <NumberField
            label="intercept"
            value={intercept}
            onChange={(v) => set({ interceptParam: v })}
            min={-3}
            max={3}
            step={0.05}
            slider={false}
          />
          <NumberField
            label="noise σ"
            value={state.noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={3}
            step={0.1}
            slider={false}
          />
          <NumberField
            label="samples"
            integer
            value={state.n}
            onChange={(v) => set({ n: v })}
            min={5}
            max={200}
            step={1}
            slider={false}
          />
          <Toggle label="show least-squares fit" value={state.showOls} onChange={(v) => set({ showOls: v })} />
        </>
      }
      readouts={[
        { label: 'your MSE', value: formatNumber(mse(slope, intercept)) },
        { label: 'least-squares MSE', value: formatNumber(mse(ols.slope, ols.intercept)) },
        {
          label: 'least-squares fit',
          value: `y = ${formatNumber(ols.slope)}x ${ols.intercept < 0 ? '−' : '+'} ${formatNumber(Math.abs(ols.intercept))}`,
        },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.3}
        build={build}
        overlay={
          <>
            <DraggablePoints
              points={[[0, intercept]]}
              labels={['intercept']}
              colour={t.fg}
              constrain={chain(alongAxis('y', 0), inBox([0, 0], [-3, 3]))}
              onChange={(p) => {
                const q = p[0]
                if (q) set({ interceptParam: snap(q[1], -3, 3) })
              }}
            />
            <DraggablePoints
              points={[[SLOPE_AT, SLOPE_AT * slope + intercept]]}
              labels={['slope']}
              colour={t.fg}
              constrain={chain(alongAxis('y', SLOPE_AT), inBox([SLOPE_AT, SLOPE_AT], [-9, 6]))}
              onChange={(p) => {
                const q = p[0]
                if (q) set({ slopeParam: snap((q[1] - intercept) / SLOPE_AT, -2, 3) })
              }}
            />
          </>
        }
      />
    </FigureFrame>
  )
}
