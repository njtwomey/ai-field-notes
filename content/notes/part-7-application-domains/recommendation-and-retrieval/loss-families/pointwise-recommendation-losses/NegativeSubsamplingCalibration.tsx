import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { linearModel } from 'omai-engine/linear'
import { expit } from 'omai-engine/numerics/special'
import { Generator, keyFromPath } from 'omai-engine/random'
import { add, linspace, mul, toFlat } from 'omai-engine/tensor'

const N = 20000
const SLOPE = 1
const GRID = toFlat(linspace(-3, 3, 61))
const X_RANGE: [number, number] = [-3, 3]
const Y_RANGE: [number, number] = [1e-4, 1]

type Base = 'rare' | 'medium' | 'common'
const BASES: Record<Base, { label: string; intercept: number }> = {
  rare: { label: 'rare clicks', intercept: -5.5 },
  medium: { label: 'medium', intercept: -4 },
  common: { label: 'common', intercept: -2.5 },
}
const BASE_OPTIONS: { value: Base; label: string }[] = (Object.keys(BASES) as Base[]).map((b) => ({
  value: b,
  label: BASES[b].label,
}))

type Impressions = { x: number[]; y: number[]; u: number[] }

/** σ(a + b·x) at every x. */
const logistic = (a: number, b: number, x: readonly number[]): number[] => toFlat(expit(add(mul(x, b), a)))

/** N impressions with one feature x ~ N(0, 1) and clicks y ~ Bernoulli(σ(a + x)); u decides which negatives are kept. */
function simulate(seed: number, intercept: number): Impressions {
  const r = new Generator(keyFromPath(0, seed))
  const x = toFlat(r.normal([N]))
  const click = toFlat(r.uniform([N]))
  const u = toFlat(r.uniform([N]))
  const p = logistic(intercept, SLOPE, x)
  return { x, y: p.map((pn, n) => (click[n] < pn ? 1 : 0)), u }
}

/** Unpenalised one-feature logistic regression on every click and the non-clicks with u < keep, each weighted by negativeWeight; returns [intercept, slope]. */
function fitLogistic(data: Impressions, keep: number, negativeWeight: number): [number, number] {
  const rows = data.x.flatMap((_, n) => (data.y[n] === 1 || data.u[n] < keep ? [n] : []))
  const fitted = linearModel({ family: 'binomial' }).fit({
    x: rows.map((n) => [data.x[n]]),
    y: rows.map((n) => data.y[n]),
    weights: rows.map((n) => (data.y[n] === 1 ? 1 : negativeWeight)),
  })
  return [fitted.params.intercept, fitted.params.coef[0]]
}

/** He et al.'s recalibration: maps a probability learnt with negatives kept at rate w back to the full-data scale. */
const recalibrate = (q: number, w: number) => q / (q + (1 - q) / w)

const pct = (v: number) => `${(100 * v).toFixed(2)}%`

/**
 * Negative subsampling and calibration. Clicks are simulated from a known logistic model; a logistic regression is fit
 * to all clicks and a fraction w of non-clicks, then corrected analytically or refit with importance weights 1/w.
 */
export function NegativeSubsamplingCalibration() {
  const t = useTokens()
  const { values, set } = useParams({ keep: 0.05, base: 'medium' as Base, seed: 7 })
  const { keep, base, seed } = values
  const intercept = BASES[base].intercept

  const data = useMemo(() => simulate(seed, intercept), [seed, intercept])
  const raw = useMemo(() => fitLogistic(data, keep, 1), [data, keep])
  const weighted = useMemo(() => fitLogistic(data, keep, 1 / keep), [data, keep])

  const stats = useMemo(() => {
    const clicks = data.y.reduce((a, b) => a + b, 0)
    const kept = data.y.filter((y, n) => y === 1 || data.u[n] < keep).length
    const q = logistic(raw[0], raw[1], data.x)
    const qw = logistic(weighted[0], weighted[1], data.x)
    const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / N
    return { clicks, kept, raw: mean(q), corrected: mean(q.map((v) => recalibrate(v, keep))), weighted: mean(qw) }
  }, [data, keep, raw, weighted])

  const build = useCallback(
    (fig: Figure) => {
      const rawCurve = logistic(raw[0], raw[1], GRID)
      return cartesian(
        [
          lines([
            { name: 'true click probability', x: GRID, y: logistic(intercept, SLOPE, GRID), colour: t.fg },
            { name: 'fit on subsampled data', x: GRID, y: rawCurve, colour: t.tab0 },
            {
              name: 'recalibrated $q / (q + (1 - q)/w)$',
              x: GRID,
              y: rawCurve.map((q) => recalibrate(q, keep)),
              colour: t.tab1,
            },
            {
              name: 'refit with negatives weighted $1/w$',
              x: GRID,
              y: logistic(weighted[0], weighted[1], GRID),
              colour: t.tab2,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'feature $x$', limits: X_RANGE },
          y: { label: '$P(\\text{click} \\mid x)$', limits: Y_RANGE, scale: 'log' },
        },
      )
    },
    [raw, weighted, intercept, keep, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Negative subsampling inflates predicted click-through rates"
      controls={
        <>
          <NumberField
            label="fraction of non-clicks kept, $w$"
            value={keep}
            onChange={(v) => set({ keep: v })}
            min={0.01}
            max={1}
            step={0.01}
          />
          <Choice label="base rate" value={base} options={BASE_OPTIONS} onChange={(v) => set({ base: v })} />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} step={1} integer />
        </>
      }
      readouts={[
        { label: 'observed CTR', value: pct(stats.clicks / N) },
        { label: 'mean prediction, subsampled fit', value: pct(stats.raw) },
        { label: 'recalibrated', value: pct(stats.corrected) },
        { label: 'importance-weighted', value: pct(stats.weighted) },
        { label: 'training rows', value: `${stats.kept} of ${N}` },
        {
          label: 'intercept shift',
          value: `${(raw[0] - weighted[0]).toFixed(2)} (−ln w = ${(-Math.log(keep)).toFixed(2)})`,
        },
      ]}
      caption="Twenty thousand simulated impressions with one feature $x$ and a known logistic click model (ink). A logistic regression is fit to every click and a fraction $w$ of the non-clicks (blue). Its predictions are too high by a factor of about $1/w$ in the odds. The recalibration formula (orange) maps them back onto the true curve without refitting. Refitting with each kept non-click weighted by $1/w$ (dashed green) also recovers the curve, but its estimate is noisier at small $w$. The y-axis is logarithmic."
    >
      <ResponsiveChart aspect={720 / 320} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
