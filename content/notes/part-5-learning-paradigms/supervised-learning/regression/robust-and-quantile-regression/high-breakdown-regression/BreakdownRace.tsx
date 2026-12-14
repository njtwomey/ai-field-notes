import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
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
import { leastTrimmedSquares } from 'omai-engine/linear'
import { keyFromPath } from 'omai-engine/random'
import { huberLine, ladLine, leverageCluster, lineAt, lineFit, reweightedLine } from '../_shared/robust'

const TRUE = { intercept: 1, slope: 1 }
const N = 50
const X_LIMITS: [number, number] = [0, 12]
const Y_LIMITS: [number, number] = [-4, 10]
const GRID = [0, 12]

/** Least squares, Huber, least absolute deviations and least trimmed squares against a cluster of bad leverage points. */
export function BreakdownRace() {
  const t = useTokens()
  const { values, set } = useParams({ fraction: 0.2, cx: 9, cy: -1, seed: 1, reweight: true as boolean })
  const { fraction, cx, cy, seed, reweight } = values

  const data = useMemo(
    () =>
      leverageCluster(seed, {
        n: N,
        fraction,
        intercept: TRUE.intercept,
        slope: TRUE.slope,
        noise: 0.3,
        range: [0, 4],
        centre: [cx, cy],
        spread: 0.25,
      }),
    [seed, fraction, cx, cy],
  )

  const fits = useMemo(() => {
    const trimmed = leastTrimmedSquares({ starts: 100 }).fit(
      { x: data.x.map((v) => [v]), y: data.y },
      { key: keyFromPath(seed, 0) },
    ).params
    const lts = { intercept: trimmed.intercept, slope: trimmed.coef[0] ?? 0 }
    return {
      ols: lineFit(data.x, data.y),
      huber: huberLine(data.x, data.y, 1.345).line,
      lad: ladLine(data.x, data.y),
      lts: reweight ? reweightedLine(lts, data.x, data.y) : lts,
    }
  }, [data, seed, reweight])

  const good = data.outlier.map((o, i) => (o ? -1 : i)).filter((i) => i >= 0)
  const bad = data.outlier.map((o, i) => (o ? i : -1)).filter((i) => i >= 0)
  const pick = (idx: number[], v: readonly number[]) => idx.map((i) => v[i] ?? 0)
  const m = bad.length

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true line', x: GRID, y: GRID.map((v) => lineAt(TRUE, v)), colour: t.muted, dash: 'dashed' },
            { name: 'least squares', x: GRID, y: GRID.map((v) => lineAt(fits.ols, v)), colour: t.tab1, width: 2 },
            { name: 'Huber', x: GRID, y: GRID.map((v) => lineAt(fits.huber, v)), colour: t.tab4, width: 2 },
            {
              name: 'least absolute deviations',
              x: GRID,
              y: GRID.map((v) => lineAt(fits.lad, v)),
              colour: t.tab6,
              width: 2,
            },
            {
              name: reweight ? 'least trimmed squares, reweighted' : 'least trimmed squares',
              x: GRID,
              y: GRID.map((v) => lineAt(fits.lts, v)),
              colour: t.tab2,
              width: 2.5,
            },
          ]),
          points([{ name: 'good points', x: pick(good, data.x), y: pick(good, data.y), colour: t.tab0, size: 5 }]),
          ...(m > 0
            ? [
                points([
                  { name: 'leverage cluster', x: pick(bad, data.x), y: pick(bad, data.y), colour: t.tab3, size: 5 },
                ]),
              ]
            : []),
        ],
        { figure: fig, x: { label: '$x$', limits: X_LIMITS }, y: { label: '$y$', limits: Y_LIMITS } },
      ),
    [fits, data, good, bad, m, reweight, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Breakdown under a cluster of leverage points"
      caption={`Fifty points: good ones on $y = 1 + x$ for $x$ in $[0, 4]$ with noise of standard deviation 0.3 (blue), and a fraction replaced by a tight cluster far to the right (amber). Drag the red handle to move the cluster. With the cluster at (9, −1) and the default seed, a single point in it pulls the least-squares slope (orange) from about 1 to 0.41. Huber (pink) and least absolute deviations (purple) resist a few cluster points (slopes 0.71 and 0.83 with five) but turn negative once the cluster holds a fifth of the data. Least trimmed squares (green) fits the 26 points with the smallest residuals. It follows the good points up to 20 cluster points; at 21 the cluster plus five good points has a smaller trimmed sum of squares (0.74) than the best 26 good points (0.80), and the fit switches to the cluster. The reweighted version refits least squares to the points within 2.5 robust standard deviations of the trimmed fit, which recovers most of the efficiency trimming gives away.`}
      controls={
        <>
          <NumberField
            label="contaminated fraction"
            value={fraction}
            onChange={(v) => set({ fraction: v })}
            min={0}
            max={0.48}
            step={0.02}
            ladder={[0, 0.04, 0.2, 0.4, 0.46]}
          />
          <Toggle label="reweight the trimmed fit" value={reweight} onChange={(v) => set({ reweight: v })} />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'points in the cluster', value: `${m} of ${N}` },
        { label: 'least-squares slope', value: formatNumber(fits.ols.slope) },
        { label: 'Huber slope', value: formatNumber(fits.huber.slope) },
        { label: 'least-absolute-deviation slope', value: formatNumber(fits.lad.slope) },
        { label: 'least-trimmed-squares slope', value: formatNumber(fits.lts.slope) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggablePoints
            points={[[cx, cy]]}
            labels={['cluster centre']}
            colour={t.tab7}
            constrain={inBox([4.5, 12], Y_LIMITS)}
            onChange={(p) => {
              const q = p[0]
              if (q) set({ cx: Math.round(q[0] * 10) / 10, cy: Math.round(q[1] * 10) / 10 })
            }}
          />
        }
      />
    </FigureFrame>
  )
}
