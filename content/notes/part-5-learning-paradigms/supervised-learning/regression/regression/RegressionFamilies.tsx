import { useCallback, useMemo } from 'react'
import { band, cartesian, lines, points, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  ResponsiveChart,
  SeedInput,
  Toggle,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  bayesianBand,
  coverage,
  cleanSample,
  GRID,
  huberLine,
  leastSquaresLine,
  lineAt,
  localLinearCurve,
  noiseSd,
  quantileBand,
  quantileLine,
  rmseToTruth,
  smoothingSplineCurve,
  trueMean,
  widthAt,
  X_RANGE,
  Z90,
} from '../_shared/families'

type View = 'loss' | 'function' | 'output'

const VIEWS: { value: View; label: string }[] = [
  { value: 'loss', label: 'change the loss' },
  { value: 'function', label: 'change the function' },
  { value: 'output', label: 'change the output' },
]

const Y_LIMITS: [number, number] = [-3, 11]
const TRUTH_Y = GRID.map(trueMean)

/** One sample fitted three ways: each view changes one part of least squares and keeps the rest. */
export function RegressionFamilies() {
  const t = useTokens()
  const { values, set } = useParams({
    view: 'loss' as View,
    outliers: true as boolean,
    seed: 7,
    ax: 8.5,
    ay: -1,
    bx: 9.5,
    by: -2,
  })
  const { view, outliers, seed, ax, ay, bx, by } = values

  const clean = useMemo(() => cleanSample(seed), [seed])
  const data = useMemo(
    () => (outliers ? { x: [...clean.x, ax, bx], y: [...clean.y, ay, by] } : clean),
    [clean, outliers, ax, ay, bx, by],
  )

  const fits = useMemo(() => {
    const ls = leastSquaresLine(data.x, data.y)
    if (view === 'loss') {
      return {
        view,
        ls,
        clean: leastSquaresLine(clean.x, clean.y),
        huber: huberLine(data.x, data.y),
        lad: quantileLine(data.x, data.y, 0.5),
      } as const
    }
    if (view === 'function') {
      const spline = smoothingSplineCurve(data.x, data.y)
      return { view, ls, spline, local: localLinearCurve(data.x, data.y) } as const
    }
    return { view, ls, bayes: bayesianBand(data.x, data.y), quantile: quantileBand(data.x, data.y) } as const
  }, [view, data, clean])

  const lineCurve = useMemo(() => GRID.map((v) => lineAt(fits.ls, v)), [fits])

  const build = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (fits.view === 'output') {
        layers.push(
          band([
            {
              name: 'Bayesian 90% predictive band',
              x: GRID,
              lower: fits.bayes.lower,
              upper: fits.bayes.upper,
              colour: t.tab4,
              opacity: 0.18,
            },
          ]),
        )
      }
      layers.push(
        lines([
          { name: 'true mean', x: GRID, y: TRUTH_Y, colour: t.muted, dash: 'dashed' },
          ...(fits.view === 'output'
            ? []
            : [{ name: 'least squares', x: GRID, y: lineCurve, colour: t.tab1, width: 2 }]),
          ...(fits.view === 'loss'
            ? [
                { name: 'Huber', x: GRID, y: GRID.map((v) => lineAt(fits.huber, v)), colour: t.tab2, width: 2.5 },
                {
                  name: 'least absolute deviations',
                  x: GRID,
                  y: GRID.map((v) => lineAt(fits.lad, v)),
                  colour: t.tab3,
                  width: 2.5,
                },
              ]
            : []),
          ...(fits.view === 'function'
            ? [
                { name: 'smoothing spline (GCV)', x: GRID, y: fits.spline.y, colour: t.tab5, width: 2.5 },
                { name: 'local linear kernel', x: GRID, y: fits.local, colour: t.tab6, width: 2.5 },
              ]
            : []),
          ...(fits.view === 'output'
            ? [
                { name: 'Bayesian predictive mean', x: GRID, y: fits.bayes.centre, colour: t.tab4, width: 2 },
                { name: '5% quantile line', x: GRID, y: fits.quantile.lower, colour: t.tab3, width: 2.5 },
                { name: '95% quantile line', x: GRID, y: fits.quantile.upper, colour: t.tab3, width: 2.5 },
              ]
            : []),
        ]),
      )
      layers.push(points([{ name: 'sample', x: clean.x, y: clean.y, colour: t.tab0, size: 4 }]))
      return cartesian(layers, {
        figure: fig,
        x: { label: '$x$', limits: X_RANGE },
        y: { label: '$y$', limits: Y_LIMITS },
      })
    },
    [fits, lineCurve, clean, t],
  )

  const readouts =
    fits.view === 'loss'
      ? [
          { label: 'slope, least squares without the outliers', value: formatNumber(fits.clean.slope) },
          { label: 'slope, least squares', value: formatNumber(fits.ls.slope) },
          { label: 'slope, Huber', value: formatNumber(fits.huber.slope) },
          { label: 'slope, least absolute deviations', value: formatNumber(fits.lad.slope) },
        ]
      : fits.view === 'function'
        ? [
            { label: 'RMS distance to true mean, line', value: formatNumber(rmseToTruth(lineCurve)) },
            { label: 'smoothing spline', value: formatNumber(rmseToTruth(fits.spline.y)) },
            { label: 'local linear', value: formatNumber(rmseToTruth(fits.local)) },
            { label: 'spline degrees of freedom', value: formatNumber(fits.spline.df) },
          ]
        : [
            {
              label: 'band width at x = 1 / x = 9, Bayesian',
              value: `${formatNumber(widthAt(fits.bayes, 1))} / ${formatNumber(widthAt(fits.bayes, 9))}`,
            },
            {
              label: 'quantile lines',
              value: `${formatNumber(widthAt(fits.quantile, 1))} / ${formatNumber(widthAt(fits.quantile, 9))}`,
            },
            {
              label: 'true 90% interval',
              value: `${formatNumber(2 * Z90 * noiseSd(1))} / ${formatNumber(2 * Z90 * noiseSd(9))}`,
            },
            {
              label: 'sample points inside, Bayesian / quantile',
              value: `${formatNumber(coverage(fits.bayes, clean.x, clean.y))} / ${formatNumber(coverage(fits.quantile, clean.x, clean.y))}`,
            },
          ]

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One sample, three ways to change least squares"
      caption={`Sixty points (blue) from omai's curve generator around the mean $2 + 0.5x + \\sin x$ (dashed grey), with noise standard deviation $0.2 + 0.08x$, so the spread grows to the right. The two red handles are outliers you can drag; the toggle removes them. "Change the loss" keeps the line and swaps the squared error for the Huber loss (omai's huber) and the absolute error (omai's quantileRegression at $\\tau = 0.5$): at seed 7 the outliers pull the least-squares slope from 0.50 to 0.38, the Huber slope stays at 0.48 and the least-absolute-deviation slope at 0.44. "Change the function" keeps the squared error and replaces the line by a cubic smoothing spline with its penalty set by generalised cross-validation (omai's makeSmoothingSpline, about 7 degrees of freedom) and by local linear kernel regression with a Gaussian kernel of bandwidth 0.8 (omai's localLinear); without the outliers both follow the curve to within an RMS distance of about 0.18, where the line is 0.67 away. "Change the output" returns a 90% band instead of a curve: Bayesian linear regression with its precisions set by the evidence (omai's maximiseEvidence and posteriorPredictive) gives a band of constant width about 3.3, while the 5% and 95% quantile lines (omai's quantileRegression) widen from 1.5 at $x = 1$ to 4.1 at $x = 9$, as the true interval does (0.92 to 3.03).`}
      controls={
        <>
          <Choice
            label="view"
            value={view}
            options={VIEWS}
            onChange={(v) => set({ view: v, outliers: v === 'loss' })}
            width="auto"
          />
          <Toggle label="two outliers" value={outliers} onChange={(v) => set({ outliers: v })} />
          <SeedInput value={seed} onChange={(v) => set({ seed: v })} />
        </>
      }
      readouts={readouts}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.3}
        build={build}
        overlay={
          outliers ? (
            <DraggablePoints
              points={[
                [ax, ay],
                [bx, by],
              ]}
              labels={['first outlier', 'second outlier']}
              colour={t.tab7}
              constrain={inBox(X_RANGE, Y_LIMITS)}
              onChange={(p) => {
                const [a, b] = p
                const r = (v: number) => Math.round(v * 20) / 20
                if (a && b) set({ ax: r(a[0]), ay: r(a[1]), bx: r(b[0]), by: r(b[1]) })
              }}
            />
          ) : undefined
        }
      />
    </FigureFrame>
  )
}
