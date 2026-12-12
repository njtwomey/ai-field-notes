import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { rmse, ses } from '../_shared/smoothing'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

const T = 120
const H = 20
const TIMES = Array.from({ length: T }, (_, t) => t + 1)
const AHEAD = Array.from({ length: H }, (_, h) => T + h + 1)
const WEIGHT_LAGS = Array.from({ length: 16 }, (_, j) => j)
const LAG_BINS = WEIGHT_LAGS.flatMap((j) => [j - 0.4, j + 0.4])
const GRID = Array.from({ length: 99 }, (_, i) => (i + 1) / 100)

/** Steady-state Kalman gain of the local-level model with signal-to-noise ratio q = σ²_η / σ²_ε. */
const kalmanAlpha = (q: number) => {
  const p = (q + Math.sqrt(q * q + 4 * q)) / 2
  return p / (p + 1)
}

/** An axis range that only grows (aifn `hold: 'union'`). */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** SES on data from a local-level model: slide α and compare it with the optimum and with the Kalman gain. */
export function SesExplorer() {
  const t = useTokens()
  const { values, set } = useParams({ alpha: 0.3, logQ: -1, seed: 1 })
  const { alpha, logQ, seed } = values
  const q = 10 ** logQ

  const data = useMemo(() => {
    const g = new Generator(keyFromPath(0, seed))
    let level = 10
    const mu: number[] = []
    const y: number[] = []
    for (let s = 0; s < T; s++) {
      level += Math.sqrt(q) * item(g.normal([]))
      mu.push(level)
      y.push(level + item(g.normal([])))
    }
    // Score each α by its one-step forecast errors after a short burn-in, so the start value ℓ_0 = y_1 matters less.
    const score = (a: number) => rmse(ses(y, a).fitted.slice(10), y.slice(10))
    const best = GRID.reduce((b, a) => (score(a) < score(b) ? a : b), GRID[0])
    return { mu, y, score, best }
  }, [q, seed])

  const r = useMemo(() => {
    const fit = ses(data.y, alpha)
    return {
      fit,
      weights: WEIGHT_LAGS.map((j) => alpha * (1 - alpha) ** j),
      error: data.score(alpha),
    }
  }, [data, alpha])

  const yRange = useHeldRange(niceRange(padRange(extentOf([...data.y, ...data.mu, ...r.fit.fitted]) ?? [0, 1], 0.04)))
  const buildSeries = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'observations y_t', x: TIMES, y: data.y, colour: t.muted, size: 4 }]),
          lines([
            { name: 'true level μ_t', x: TIMES, y: data.mu, colour: t.fg, width: 2 },
            { name: 'SES forecast ŷ_{t|t−1}', x: TIMES, y: r.fit.fitted, colour: t.tab0, width: 2 },
            {
              name: 'forecast ŷ_{T+h|T}',
              x: AHEAD,
              y: AHEAD.map(() => r.fit.level),
              colour: t.tab0,
              width: 2,
              dash: 'dashed',
            },
          ]),
        ],
        { figure: fig, x: { label: 't', limits: [0, T + H + 1] }, y: { label: 'y_t', limits: yRange } },
      ),
    [data, r, t, yRange],
  )
  const buildWeights = useCallback(
    (fig: Figure) =>
      cartesian(
        [histogram(WEIGHT_LAGS, { bins: LAG_BINS, weights: r.weights, name: 'weight on y_{T−j}', colour: t.tab1, opacity: 1 })],
        { figure: fig, x: { label: 'lag j', limits: [-0.5, 15.5] }, y: { label: 'weight', limits: [0, 1] } },
      ),
    [r, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Simple exponential smoothing"
      caption="Data from a local-level model: a random-walk level μ_t with step variance q, observed with unit-variance noise. The solid line is the one-step-ahead SES forecast, which is the previous smoothed level; the dashed line is the flat forecast beyond the data. A small α averages over a long window and lags the level; α near 1 copies the last observation and follows the noise. The lower chart shows the weights α(1 − α)^j that the current level puts on past observations. The error-minimising α scatters around the steady-state Kalman gain for the same q; with 120 points the scatter is wide, and it narrows for longer series."
      controls={
        <>
          <NumberField label="smoothing α" value={alpha} onChange={(v) => set({ alpha: v })} min={0.01} max={1} step={0.01} />
          <NumberField
            label="signal-to-noise q"
            value={q}
            onChange={(v) => set({ logQ: Math.min(1, Math.max(-3, Math.log10(v))) })}
            min={0.001}
            max={10}
            log
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={30} step={1} integer />
        </>
      }
      readouts={[
        { label: 'one-step RMSE at α', value: formatNumber(r.error) },
        { label: 'best α on this series', value: formatNumber(data.best) },
        { label: 'Kalman steady-state α for q', value: formatNumber(kalmanAlpha(q)) },
      ]}
    >
      <div className="space-y-3">
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={buildSeries} />
        <ResponsiveChart aspect={720 / 130} narrowAspect={2.8} build={buildWeights} />
      </div>
    </FigureFrame>
  )
}
