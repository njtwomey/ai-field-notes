import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, useHeldRange } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { lstsq as solveLeastSquares } from 'omai-engine/numerics/linalg'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'

/** Forecast horizon H and look-back length L = 3H, in time steps. */
const H = 12
const L = 3 * H
const STEPS = Array.from({ length: L + H }, (_, i) => i - L)
const BACK = STEPS.filter((n) => n < 0)
const FORE = STEPS.filter((n) => n >= 0)
/** N-BEATS time grid: t = n / H, so the forecast window is [0, 1) and the look-back window is [-3, 0). */
const tOf = (n: number) => n / H

/** Noise-free signal: a gently curved trend plus a seasonal cycle of period H with three harmonics. */
const trueSignal = (n: number) => {
  const t = tOf(n)
  return (
    20 +
    3 * t +
    1.2 * t * t +
    4 * Math.sin(2 * Math.PI * t) +
    1.5 * Math.cos(4 * Math.PI * t) +
    0.8 * Math.sin(6 * Math.PI * t)
  )
}
const TRUTH = STEPS.map(trueSignal)

/** Polynomial trend basis [1, t, ..., t^p]. */
const trendBasis = (p: number) => (n: number) => Array.from({ length: p + 1 }, (_, j) => tOf(n) ** j)
/** Fourier seasonality basis [cos 2πit, sin 2πit], i = 1..K. The constant column is left to the trend stack. */
const seasonBasis = (K: number) => (n: number) =>
  Array.from({ length: K }, (_, j) => [
    Math.cos(2 * Math.PI * (j + 1) * tOf(n)),
    Math.sin(2 * Math.PI * (j + 1) * tOf(n)),
  ]).flat()

/** Least-squares coefficients of a small basis (omai's QR solve); an empty basis has no coefficients. */
const lstsq = (rows: number[][], y: number[]): number[] =>
  (rows[0]?.length ?? 0) === 0 ? [] : toFlat(solveLeastSquares(rows, y))

const X_LIMITS: Range = [-L, H - 1]

const dot = (a: number[], b: number[]) => a.reduce((s, v, i) => s + v * b[i], 0)
const rmse = (a: number[], b: number[]) => Math.sqrt(a.reduce((s, v, i) => s + (v - b[i]) ** 2, 0) / a.length)

/**
 * The interpretable N-BEATS decomposition with its networks replaced by least squares: a trend stack fits a polynomial
 * to the look-back window and passes on the residual, and a seasonality stack fits a Fourier series to that residual.
 * Both bases extend over the forecast window, which gives the two partial forecasts.
 */
export function BasisFit() {
  const tk = useTokens()
  const { values: state, set } = useParams({ degree: 2, harmonics: 3, noise: 1, seed: 3 })

  const r = useMemo(() => {
    const g = new Generator(keyFromPath(0, state.seed))
    const y = TRUTH.map((v) => v + state.noise * item(g.normal([])))
    const yBack = y.slice(0, L)

    const T = trendBasis(state.degree)
    const thetaT = lstsq(BACK.map(T), yBack)
    const trend = STEPS.map((n) => dot(T(n), thetaT))

    // Doubly residual stacking: the seasonality stack sees the look-back window minus the trend stack's backcast.
    const residual = yBack.map((v, i) => v - trend[i])
    const S = seasonBasis(state.harmonics)
    const thetaS = state.harmonics > 0 ? lstsq(BACK.map(S), residual) : []
    const season = STEPS.map((n) => (state.harmonics > 0 ? dot(S(n), thetaS) : 0))

    const total = trend.map((v, i) => v + season[i])
    return {
      y,
      yBack,
      trend,
      season,
      total,
      backErr: rmse(total.slice(0, L), yBack),
      foreErr: rmse(total.slice(L), TRUTH.slice(L)),
      coefs: state.degree + 1 + 2 * state.harmonics,
    }
  }, [state.degree, state.harmonics, state.noise, state.seed])

  const dataRange = useHeldRange(niceRange(padRange(extentOf([...r.y, ...r.total]) ?? [0, 1], 0.04)))
  const partRange = useHeldRange(niceRange(padRange(extentOf([...r.trend, ...r.season]) ?? [-1, 1], 0.04)))
  const buildData = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'observed look-back', x: BACK, y: r.yBack, colour: tk.tab0, width: 2 },
            { name: 'future values', x: FORE, y: r.y.slice(L), colour: tk.tab0, width: 2, dash: 'dashed' },
            { name: 'backcast + forecast', x: STEPS, y: r.total, colour: tk.fg, width: 2 },
          ]),
        ],
        { figure: fig, x: { label: 'time step $n$', limits: X_LIMITS }, y: { label: '$y$', limits: dataRange } },
      ),
    [r, tk, dataRange],
  )
  const buildParts = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'trend stack', x: STEPS, y: r.trend, colour: tk.tab1, width: 2 },
            { name: 'seasonality stack', x: STEPS, y: r.season, colour: tk.tab2, width: 2 },
          ]),
        ],
        { figure: fig, x: { label: 'time step $n$', limits: X_LIMITS }, y: { label: 'component', limits: partRange } },
      ),
    [r, tk, partRange],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Trend and seasonality bases"
      caption="A series of 48 steps: a look-back window of $L = 36$ steps ($n < 0$) and a forecast window of $H = 12$ ($n \geq 0$), on the N-BEATS grid $t = n / H$. The trend stack fits a polynomial of degree $p$ in $t$ to the look-back window by least squares; the seasonality stack fits $K$ Fourier harmonics of period $H/i$ to what the trend leaves. Each basis is then evaluated over the forecast window, and the forecast is the sum of the two partial forecasts. In N-BEATS the coefficients come from fully connected networks; here they come from least squares, so the figure shows only what the bases can express. A high polynomial degree fits the look-back window more closely and extrapolates wildly. Too few harmonics leave seasonal shape in the residual."
      controls={
        <>
          <NumberField
            label="polynomial degree $p$"
            value={state.degree}
            onChange={(v) => set({ degree: v })}
            min={0}
            max={4}
            step={1}
            integer
          />
          <NumberField
            label="harmonics $K$"
            value={state.harmonics}
            onChange={(v) => set({ harmonics: v })}
            min={0}
            max={6}
            step={1}
            integer
          />
          <NumberField
            label="noise sd"
            value={state.noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={4}
            step={0.1}
          />
          <NumberField
            label="seed"
            value={state.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={30}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'coefficients (p + 1) + 2K', value: String(r.coefs) },
        { label: 'look-back RMSE', value: formatNumber(r.backErr) },
        { label: 'forecast RMSE vs true signal', value: formatNumber(r.foreErr) },
      ]}
    >
      <div className="space-y-3">
        <ResponsiveChart aspect={720 / 240} narrowAspect={1.6} build={buildData} />
        <ResponsiveChart aspect={720 / 180} narrowAspect={2.2} build={buildParts} />
      </div>
    </FigureFrame>
  )
}
