import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, rug } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { rootMeanSquaredError } from 'omai-engine/metrics'
import { cubicSpline, interp, pchip } from 'omai-engine/numerics/interpolate'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'

const SPAN = 20
/** The sinusoid's frequency (cycles per unit time) and the share of the span the three gaps cover. */
const FREQUENCY = 0.15
const GAP_FRACTION = 0.35
const METHODS = [
  { value: 'linear', label: 'linear' },
  { value: 'pchip', label: 'monotone cubic (PCHIP)' },
  { value: 'spline', label: 'natural cubic spline' },
] as const
type Method = (typeof METHODS)[number]['value']
/** Each interpolant through the samples (t, y), evaluated on the grid. */
const INTERPOLANT: Record<Method, (t: number[], y: number[], grid: number[]) => number[]> = {
  linear: (t, y, grid) => toFlat(interp(grid, t, y)),
  pchip: (t, y, grid) => toFlat(pchip(t, y).evaluate(grid)),
  spline: (t, y, grid) => toFlat(cubicSpline(t, y, 'natural').evaluate(grid)),
}

/**
 * A unit sinusoid of random phase sampled at n uneven times with Gaussian noise of sd `noise`. Three gaps of random
 * lengths cover GAP_FRACTION of the span without overlapping; the times are uniform on the rest of the span.
 */
function gappySinusoid(seed: number, n: number, noise: number) {
  const g = new Generator(keyFromPath(0, 'resample-gaps', seed))
  const shares = toFlat(g.uniform([3], 0.2, 1.2))
  const total = shares.reduce((a, b) => a + b, 0)
  const lengths = shares.map((v) => (v / total) * GAP_FRACTION * SPAN)
  const free = SPAN * (1 - GAP_FRACTION)
  const cuts = toFlat(g.uniform([3], 0, free)).sort((a, b) => a - b)
  let shift = 0
  const gaps = cuts.map((c, i): [number, number] => {
    const gap: [number, number] = [c + shift, c + shift + lengths[i]]
    shift += lengths[i]
    return gap
  })
  // A time drawn on the free length steps over every gap that starts before it.
  const t = toFlat(g.uniform([n], 0, free))
    .map((u) => gaps.reduce((v, [a, b]) => (v >= a ? v + b - a : v), u))
    .sort((a, b) => a - b)
  const phase = 2 * Math.PI * item(g.uniform([]))
  const truth = (u: number) => Math.sin(2 * Math.PI * FREQUENCY * u + phase)
  const z = toFlat(g.normal([n]))
  return { t, y: t.map((u, i) => truth(u) + noise * z[i]), truth }
}

/** Irregular samples with gaps, resampled onto a regular grid by three interpolants. */
export function ResampleGaps() {
  const { values, set } = useParams({ method: 'linear' as Method, step: 0.25, n: 40, noise: 0.05, seed: 1 })
  const { method, step, n, noise, seed } = values
  const view = useMemo(() => {
    const { t, y, truth } = gappySinusoid(seed, n, noise)
    const grid: number[] = []
    for (let u = t[0]; u <= t[t.length - 1] + 1e-9; u += step) grid.push(u)
    const fitted = INTERPOLANT[method](t, y, grid)
    const dense = Array.from({ length: 401 }, (_, i) => (i / 400) * SPAN)
    const longestGap = Math.max(...t.slice(1).map((u, i) => u - t[i]))
    return {
      t,
      y,
      grid,
      fitted,
      dense,
      truth: dense.map(truth),
      rmse: rootMeanSquaredError(grid.map(truth), fitted).estimate.value,
      longestGap,
    }
  }, [method, step, n, noise, seed])
  const tk = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'true curve',
              x: view.dense,
              y: view.truth,
              colour: tk.muted,
              dash: 'dashed',
              width: 1,
              opacity: 0.7,
            },
            { name: 'resampled', x: view.grid, y: view.fitted, colour: tk.tab1, width: 1, opacity: 0.45 },
          ]),
          points([
            { name: 'resampled grid', x: view.grid, y: view.fitted, colour: tk.tab1, symbol: 'rect', size: 5 },
            { name: 'observed samples', x: view.t, y: view.y, colour: tk.tab0 },
          ]),
          rug(view.t, { name: 'sample times', colour: tk.muted }),
        ],
        { figure: fig, x: { label: 'time t', limits: [0, SPAN] }, y: { label: 'y', limits: [-2, 2] } },
      ),
    [view, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Resampling across gaps"
      caption="Dots: a sinusoid sampled at irregular times, with three gaps that cover about a third of the span. Squares: the series resampled onto a regular grid of step Δ by the chosen interpolant. Dashed: the true curve. Inside the observed stretches every interpolant is close to the truth. Inside a gap each one invents a curve that the data do not support: linear interpolation draws a straight chord, the monotone cubic never overshoots the neighbouring samples, and the natural spline can swing past them. The error readout compares the grid values with the true curve."
      controls={
        <>
          <Select label="interpolation" value={method} options={METHODS} onChange={(v) => set({ method: v })} />
          <NumberField
            label="grid step Δ"
            value={step}
            onChange={(v) => set({ step: v })}
            min={0.05}
            max={2}
            ladder={[0.1, 0.25, 0.5, 1]}
            slider={false}
          />
          <NumberField
            label="samples"
            value={n}
            onChange={(v) => set({ n: v })}
            min={8}
            max={200}
            integer
            ladder={[20, 40, 100]}
            slider={false}
          />
          <NumberField
            label="noise sd"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.5}
            step={0.01}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'grid points', value: String(view.grid.length) },
        { label: 'longest gap', value: formatNumber(view.longestGap) },
        { label: 'RMSE on the grid', value: formatNumber(view.rmse) },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
