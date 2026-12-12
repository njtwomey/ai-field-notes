import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { Choice, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, std } from 'omai-engine/tensor'
import { acf, seasonalDecompose } from 'omai-engine/timeseries'

const M = 12
const YEARS = 8
const T = M * YEARS
const TIMES = Array.from({ length: T }, (_, t) => t + 1)
/** Times at which the centred moving average exists: half a period is lost at each end. */
const INNER = TIMES.slice(M / 2, T - M / 2)
const inner = (xs: readonly number[]) => xs.slice(M / 2, T - M / 2)
/** A fixed seasonal shape with mean 0 and peak near 1: a main annual cycle plus a smaller half-year harmonic. */
const SHAPE = Array.from(
  { length: M },
  (_, j) => Math.sin((2 * Math.PI * j) / M) + 0.4 * Math.cos((4 * Math.PI * j) / M),
)

type Form = 'additive' | 'multiplicative'

const X_LIMITS: Range = [0, T + 1]
const INNER_BINS = INNER.flatMap((t) => [t - 0.4, t + 0.4])
const FORMS: { value: Form; label: string }[] = [
  { value: 'additive', label: 'additive' },
  { value: 'multiplicative', label: 'multiplicative' },
]

/** An axis range that only grows (aifn `hold: 'union'`), and starts again when `key` changes. */
function useHeldRange(fit: Range, key = ''): Range {
  const [held, setHeld] = useState<{ key: string; range: Range }>({ key, range: fit })
  const next = held.key === key ? (unionRange([held.range, fit]) ?? fit) : fit
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

const fitted = (values: readonly number[]): Range =>
  niceRange(padRange(extentOf(values.filter(Number.isFinite)) ?? [-1, 1], 0.04))

/** Generate additive or multiplicative seasonal data and decompose it either way. */
export function DecompositionExplorer() {
  const tk = useTokens()
  const { values: state, set } = useParams({ truth: 'multiplicative' as Form, form: 'additive' as Form, noise: 1, seed: 2 })

  const r = useMemo(() => {
    const g = new Generator(keyFromPath(0, state.seed))
    const level = TIMES.map((t) => 50 + 1.2 * t + 8 * Math.sin((2 * Math.PI * t) / 60))
    const y = level.map((l, t) => {
      const s = SHAPE[t % M]
      const e = state.noise * item(g.normal([]))
      return state.truth === 'additive' ? l + 15 * s + e : l * (1 + 0.2 * s) + e
    })
    // Classical decomposition: a centred 2×m moving average for the trend, averaged detrended values for the season.
    const d = seasonalDecompose(y, M, { model: state.form })
    // The remainder in the data's own units, so the two forms can be compared on one axis.
    const remainder = y.map((v, t) =>
      state.form === 'additive' ? v - d.trend[t] - d.seasonal[t] : v - d.trend[t] * d.seasonal[t],
    )
    const rem = inner(remainder)
    // The lag-12 sample autocorrelation of the remainder is near 0 when it holds no seasonal pattern.
    return { y, trend: inner(d.trend), seasonal: d.seasonal, rem, lag12: acf(rem, M).acf[M], sd: item(std(rem)) }
  }, [state.truth, state.form, state.noise, state.seed])

  const dataRange = useHeldRange(fitted([...r.y, ...r.trend]))
  // Additive indices are in data units and multiplicative ones are ratios near 1, so each form holds its own range.
  const seasonalRange = useHeldRange(fitted(r.seasonal), state.form)
  const remRange = useHeldRange(fitted([...r.rem, 0]))
  const buildData = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'data y_t', x: TIMES, y: r.y, colour: tk.tab0, width: 2 },
            { name: 'trend (2×12 moving average)', x: INNER, y: r.trend, colour: tk.fg, width: 2 },
          ]),
        ],
        { figure: fig, x: { label: 'month t', limits: X_LIMITS }, y: { label: 'y_t', limits: dataRange } },
      ),
    [r, tk, dataRange],
  )
  const buildSeasonal = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'seasonal', x: TIMES, y: r.seasonal, colour: tk.tab1, width: 2 }])], {
        figure: fig,
        x: { label: 'month t', limits: X_LIMITS },
        y: { label: state.form === 'additive' ? 'S_t' : 'S_t (ratio)', limits: seasonalRange },
      }),
    [r, tk, seasonalRange, state.form],
  )
  const buildRemainder = useCallback(
    (fig: Figure) =>
      cartesian([histogram(INNER, { bins: INNER_BINS, weights: r.rem, name: 'remainder', colour: tk.tab2, opacity: 1 })], {
        figure: fig,
        x: { label: 'month t', limits: X_LIMITS },
        y: { label: 'remainder', limits: remRange },
      }),
    [r, tk, remRange],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Classical decomposition"
      caption="Monthly data over eight years: a rising trend with a slow wave, an annual seasonal pattern, and Gaussian noise. The data are generated with additive seasonality (a fixed swing) or multiplicative seasonality (a swing proportional to the level). The decomposition estimates the trend with a centred 2×12 moving average, then averages the detrended values month by month. Fitting an additive decomposition to multiplicative data forces one average swing on every year. The remainder then holds a seasonal pattern of its own, large at both ends of the series where the true swing is furthest from the average, and its lag-12 autocorrelation is high. The matching form leaves only noise."
      controls={
        <>
          <Choice label="data generated as" value={state.truth} options={FORMS} onChange={(v) => set({ truth: v })} />
          <Choice label="decomposition" value={state.form} options={FORMS} onChange={(v) => set({ form: v })} />
          <NumberField label="noise sd" value={state.noise} onChange={(v) => set({ noise: v })} min={0} max={5} step={0.1} />
          <NumberField label="seed" value={state.seed} onChange={(v) => set({ seed: v })} min={1} max={30} step={1} integer />
        </>
      }
      readouts={[
        { label: 'remainder sd', value: formatNumber(r.sd) },
        { label: 'remainder autocorrelation at lag 12', value: formatNumber(r.lag12) },
      ]}
    >
      <div className="space-y-3">
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.8} build={buildData} />
        <ResponsiveChart aspect={720 / 130} narrowAspect={2.8} build={buildSeasonal} />
        <ResponsiveChart aspect={720 / 130} narrowAspect={2.8} build={buildRemainder} />
      </div>
    </FigureFrame>
  )
}
