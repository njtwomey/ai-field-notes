import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ladLine, lineAt, lineFit, skewedLine } from '../_shared/robust'

const TRUE = { intercept: 1, slope: 0.8 }
const X_LIMITS: [number, number] = [0, 10]
const Y_LIMITS: [number, number] = [-4, 14]
const GRID = [0, 10]

/** Least squares against least absolute deviations on right-skewed noise, with one point the reader can drag. */
export function MedianVersusMean() {
  const t = useTokens()
  const { values, set } = useParams({ sigma: 0.8, n: 40, seed: 1, px: 3, py: 3.2 })
  const { sigma, n, seed, px, py } = values

  const data = useMemo(() => {
    const d = skewedLine(seed, { n, intercept: TRUE.intercept, slope: TRUE.slope, sigma, range: [0, 4] })
    return { x: [...d.x, px], y: [...d.y, py], shift: d.medianShift }
  }, [seed, n, sigma, px, py])

  const fits = useMemo(() => ({ ols: lineFit(data.x, data.y), lad: ladLine(data.x, data.y) }), [data])
  const median = useMemo(() => ({ intercept: TRUE.intercept + data.shift, slope: TRUE.slope }), [data.shift])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true mean', x: GRID, y: GRID.map((v) => lineAt(TRUE, v)), colour: t.tab1, dash: 'dashed' },
            { name: 'true median', x: GRID, y: GRID.map((v) => lineAt(median, v)), colour: t.tab2, dash: 'dashed' },
            { name: 'least squares', x: GRID, y: GRID.map((v) => lineAt(fits.ols, v)), colour: t.tab1, width: 2.5 },
            {
              name: 'least absolute deviations',
              x: GRID,
              y: GRID.map((v) => lineAt(fits.lad, v)),
              colour: t.tab2,
              width: 2.5,
            },
          ]),
          points([{ name: 'data', x: data.x.slice(0, -1), y: data.y.slice(0, -1), colour: t.tab0, size: 5 }]),
        ],
        { figure: fig, x: { label: '$x$', limits: X_LIMITS }, y: { label: '$y$', limits: Y_LIMITS } },
      ),
    [fits, data, median, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Mean and median lines under skewed noise"
      caption={`${n} points on $[0, 4]$ with noise $\\exp(\\sigma z) - \\exp(\\sigma^2/2)$: mean zero, long right tail. The dashed lines are the true conditional mean (orange) and median (green); the solid lines are the least-squares (orange) and least-absolute-deviation (green) fits; standard-normal $z$ draws the noise. The two fits estimate different lines, separated by the gap between the noise's mean and median. Drag the amber point up and down: it barely moves the median line while it sits among the data, and moves the mean line in proportion. Drag it far to the right and down: a point with extreme $x$ is a leverage point, and it tilts both lines.`}
      controls={
        <>
          <NumberField
            label="skewness $\sigma$"
            value={sigma}
            onChange={(v) => set({ sigma: v })}
            min={0.1}
            max={1.5}
            step={0.05}
            ladder={[0.2, 0.5, 0.8, 1.2]}
          />
          <NumberField
            label="points"
            value={n}
            onChange={(v) => set({ n: v })}
            min={10}
            max={80}
            integer
            ladder={[20, 40, 80]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'true mean line', value: `${formatNumber(TRUE.intercept)} + ${formatNumber(TRUE.slope)}x` },
        {
          label: 'true median line',
          value: `${formatNumber(median.intercept)} + ${formatNumber(median.slope)}x`,
        },
        {
          label: 'least squares',
          value: `${formatNumber(fits.ols.intercept)} + ${formatNumber(fits.ols.slope)}x`,
        },
        {
          label: 'least absolute deviations',
          value: `${formatNumber(fits.lad.intercept)} + ${formatNumber(fits.lad.slope)}x`,
        },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggablePoints
            points={[[px, py]]}
            labels={['your point']}
            colour={t.tab3}
            constrain={inBox(X_LIMITS, Y_LIMITS)}
            onChange={(p) => {
              const q = p[0]
              if (q) set({ px: Math.round(q[0] * 20) / 20, py: Math.round(q[1] * 20) / 20 })
            }}
          />
        }
      />
    </FigureFrame>
  )
}
