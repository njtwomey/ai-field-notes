import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { Choice, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { rmse, smooth, type Seasonality } from '../_shared/smoothing'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

const M = 12
const TRAIN = 6 * M
const TEST = 2 * M
const TRAIN_T = Array.from({ length: TRAIN }, (_, t) => t + 1)
const TEST_T = Array.from({ length: TEST }, (_, h) => TRAIN + h + 1)
/** Seasonal shape with mean 0: a summer peak and a smaller winter bump. */
const SHAPE = Array.from(
  { length: M },
  (_, j) => Math.sin((2 * Math.PI * (j - 2)) / M) + 0.3 * Math.cos((4 * Math.PI * j) / M),
)
const SEASONALITIES: { value: Seasonality; label: string }[] = [
  { value: 'additive', label: 'additive' },
  { value: 'multiplicative', label: 'multiplicative' },
  { value: 'none', label: 'none (Holt)' },
]

/** An axis range that only grows (aifn `hold: 'union'`). */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** Holt–Winters on monthly data whose seasonal swing grows with the level; fit on six years, forecast two. */
export function HoltWintersExplorer() {
  const t = useTokens()
  const { values, set } = useParams({
    seasonality: 'multiplicative' as Seasonality,
    alpha: 0.3,
    beta: 0.05,
    gamma: 0.2,
    phi: 1,
    seed: 5,
  })
  const { seasonality, alpha, beta, gamma, phi, seed } = values

  const data = useMemo(() => {
    const g = new Generator(keyFromPath(0, seed))
    const y = Array.from({ length: TRAIN + TEST }, (_, s) => {
      const level = 100 + 2 * s
      return level * (1 + 0.25 * SHAPE[s % M]) * (1 + 0.03 * item(g.normal([])))
    })
    return { train: y.slice(0, TRAIN), test: y.slice(TRAIN) }
  }, [seed])

  const r = useMemo(() => {
    const fit = smooth(data.train, { alpha, beta, gamma, phi, trend: true, seasonality, m: M }, TEST)
    return {
      fit,
      trainError: rmse(fit.fitted.slice(M), data.train.slice(M)),
      testError: rmse(fit.forecast, data.test),
    }
  }, [data, alpha, beta, gamma, phi, seasonality])

  const yRange = useHeldRange(
    niceRange(padRange(extentOf([...data.train, ...data.test, ...r.fit.fitted.slice(M), ...r.fit.forecast]) ?? [0, 1], 0.04)),
  )
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            { name: 'data (training)', x: TRAIN_T, y: data.train, colour: t.muted, size: 5 },
            { name: 'data (held out)', x: TEST_T, y: data.test, colour: t.fg, size: 8 },
          ]),
          lines([
            { name: 'one-step forecast', x: TRAIN_T.slice(M), y: r.fit.fitted.slice(M), colour: t.tab0, width: 2 },
            { name: 'forecast from t = 72', x: TEST_T, y: r.fit.forecast, colour: t.tab1, width: 2 },
          ]),
        ],
        { figure: fig, x: { label: 'month t', limits: [0, TRAIN + TEST + 1] }, y: { label: 'y_t', limits: yRange } },
      ),
    [data, r, t, yRange],
  )

  const field = (label: string, value: number, onChange: (v: number) => void, min: number, max: number) => (
    <NumberField label={label} value={value} onChange={onChange} min={min} max={max} step={0.01} />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Holt–Winters forecasting"
      caption="Six years of monthly data with a linear trend and a seasonal swing proportional to the level (grey), and two held-out years (large points). The blue line is the one-step-ahead forecast over the training years, shown after the first year, which only initialises the states. The orange line forecasts the held-out years from the end of the training data. α, β* and γ set how fast the level, slope and seasonal states adapt; φ < 1 damps the trend. Additive seasonality underestimates the swing at the end of the series, where the level is highest; multiplicative seasonality scales it."
      controls={
        <>
          <Choice label="seasonality" value={seasonality} options={SEASONALITIES} onChange={(v) => set({ seasonality: v })} />
          {field('level α', alpha, (v) => set({ alpha: v }), 0.01, 1)}
          {field('slope β*', beta, (v) => set({ beta: v }), 0, 1)}
          {field('season γ', gamma, (v) => set({ gamma: v }), 0, 1)}
          {field('damping φ', phi, (v) => set({ phi: v }), 0.8, 1)}
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={30} step={1} integer />
        </>
      }
      readouts={[
        { label: 'one-step RMSE, training', value: formatNumber(r.trainError) },
        { label: 'RMSE, held-out forecast', value: formatNumber(r.testError) },
      ]}
    >
      <ResponsiveChart aspect={720 / 320} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
