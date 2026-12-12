import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, lines, type Curve } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { joinPaths } from '../_shared/sde'
import { chi2, normal } from 'omai-engine/dists'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, toFlat } from 'omai-engine/tensor'

type Integrand = 'constant' | 'steps' | 'ramp' | 'fade' | 'path'

const PATHS = 4000
const STEPS = 200
/** Paths whose traces are kept for drawing; the histogram always uses all PATHS. */
const MAX_DRAWN = 30

/** Each integrand: its horizon T, the function h(t) (unused for `path`, whose integrand is the path) and the exact variance. */
const INTEGRANDS: Record<Integrand, { label: string; T: number; h: (t: number) => number; variance: number }> = {
  constant: { label: 'constant 3', T: 2, h: () => 3, variance: 18 },
  steps: { label: '2, −1, 0.5', T: 2, h: (t) => (t < 0.5 ? 2 : t < 1.5 ? -1 : 0.5), variance: 3.125 },
  ramp: { label: 'ramp t', T: 1, h: (t) => t, variance: 1 / 3 },
  fade: { label: 'exponential e^−(1−t)', T: 1, h: (t) => Math.exp(-(1 - t)), variance: (1 - Math.exp(-2)) / 2 },
  path: { label: 'the path W', T: 1, h: () => 0, variance: 0.5 },
}

/**
 * Density of ½(W² − T) for W ~ N(0, T), the exact law of ∫₀ᵀ W dW, at each y: (2y + T)/T is chi-squared with one
 * degree of freedom, so the density is (2/T) times the chi-squared density there (zero for 2y + T ≤ 0).
 */
function itoWdWDensity(ys: number[], T: number): number[] {
  const u = ys.map((y) => (2 * y + T) / T)
  const density = toFlat(chi2(1).prob(u.map((v) => Math.max(v, 0))))
  return density.map((v, i) => ((u[i] ?? 0) > 0 ? (2 * v) / T : 0))
}

const OPTIONS: { value: Integrand; label: string }[] = (Object.keys(INTEGRANDS) as Integrand[]).map((k) => ({
  value: k,
  label: INTEGRANDS[k].label,
}))
const BINS = 50

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** The padded, rounded range of every y value of some curves. */
const fitOf = (ys: readonly number[], fallback: Range): Range => niceRange(padRange(extentOf(ys) ?? fallback, 0.04))

/**
 * Simulated Itô integrals ∫ h dW for a deterministic integrand (Gaussian with variance ∫ h² dt) or for the integrand h = W
 * (not Gaussian: ½(W_T² − T)). Each path uses left-point sums over 200 steps.
 */
export function IntegrandDistribution() {
  const tk = useTokens()
  const { values: state, set } = useParams({ integrand: 'steps' as Integrand, count: 10, seed: 1 })
  const spec = INTEGRANDS[state.integrand]

  const sim = useMemo(() => {
    const rs = new Generator(keyFromPath(0, state.seed))
    const dt = spec.T / STEPS
    const sd = Math.sqrt(dt)
    const values = new Float64Array(PATHS)
    // The first MAX_DRAWN paths keep their traces of W and of the running integral, for drawing.
    const wTraces: number[][] = []
    const sumTraces: number[][] = []
    for (let p = 0; p < PATHS; p++) {
      let w = 0
      let sum = 0
      const keep = p < MAX_DRAWN
      const wTrace = [0]
      const sumTrace = [0]
      for (let j = 0; j < STEPS; j++) {
        const t = j * dt
        const dW = sd * item(rs.normal([]))
        const h = state.integrand === 'path' ? w : spec.h(t)
        sum += h * dW
        w += dW
        if (keep) {
          wTrace.push(w)
          sumTrace.push(sum)
        }
      }
      values[p] = sum
      if (keep) {
        wTraces.push(wTrace)
        sumTraces.push(sumTrace)
      }
    }
    let mean = 0
    for (const v of values) mean += v / PATHS
    let variance = 0
    for (const v of values) variance += (v - mean) ** 2 / (PATHS - 1)
    return { values, mean, variance, wTraces, sumTraces }
  }, [state.integrand, state.seed, spec])

  const ts = useMemo(() => Array.from({ length: STEPS + 1 }, (_, j) => (j * spec.T) / STEPS), [spec])

  const { integrandCurves, runningCurves } = useMemo(() => {
    const many = state.count > 1
    const thin = many ? { width: 1, opacity: 0.45 } : {}
    const shown = sim.sumTraces.slice(0, state.count)
    const integrandCurves: Curve[] =
      state.integrand === 'path'
        ? [
            {
              name: many ? 'h(t) = W(t), sample paths' : 'h(t) = W(t), one sample path',
              ...joinPaths(sim.wTraces.slice(0, state.count).map((w) => ({ x: ts, y: w }))),
              colour: tk.tab0,
              ...thin,
            },
          ]
        : [{ name: 'h(t)', x: ts, y: ts.map((t) => spec.h(t)), colour: tk.tab0 }]
    // Variance of the running integral: t²/2 for h = W, else the left-point sum of h² dt (the isometry).
    const dt = spec.T / STEPS
    const v: number[] = [0]
    for (let j = 0; j < STEPS; j++)
      v.push(state.integrand === 'path' ? ts[j + 1] ** 2 / 2 : v[j] + spec.h(ts[j]) ** 2 * dt)
    const runningCurves: Curve[] = [
      {
        name: many ? 'running integrals, sample paths' : 'running integral, one sample path',
        ...joinPaths(shown.map((y) => ({ x: ts, y }))),
        colour: tk.tab3,
        ...thin,
      },
      {
        name: '± 2 sd, sd² = ∫₀ᵗ h² ds',
        ...joinPaths([1, -1].map((sgn) => ({ x: ts, y: v.map((vv) => sgn * 2 * Math.sqrt(vv)) }))),
        colour: tk.tab1,
        dash: 'dashed',
      },
    ]
    return { integrandCurves, runningCurves }
  }, [state.integrand, sim, spec, ts, state.count, tk])

  const { hist, below } = useMemo(() => {
    const sd = Math.sqrt(spec.variance)
    const lo = state.integrand === 'path' ? -0.75 : -4 * sd
    const hi = state.integrand === 'path' ? 3 : 4 * sd
    const grid = Array.from({ length: 241 }, (_, i) => lo + ((hi - lo) * i) / 240)
    const gaussian = toFlat(normal(0, sd).prob(grid))
    const theory = state.integrand === 'path' ? itoWdWDensity(grid, spec.T) : gaussian
    const values = Array.from(sim.values)
    // Scaled by all the paths, so values outside [lo, hi] still count in the total.
    const weight = BINS / (PATHS * (hi - lo))
    const curves: Curve[] = [
      {
        name: state.integrand === 'path' ? 'exact density of ½(W² − 1)' : `N(0, ${formatNumber(spec.variance)})`,
        x: grid,
        y: theory,
        colour: tk.tab1,
      },
    ]
    if (state.integrand === 'path')
      curves.push({
        name: 'Gaussian with the same variance',
        x: grid,
        y: gaussian,
        colour: tk.tab2,
        dash: 'dashed',
      })
    const layer = histogram(values, {
      bins: BINS,
      range: [lo, hi],
      weights: values.map(() => weight),
      name: `${PATHS} simulated integrals`,
      colour: tk.muted,
    })
    let below = 0
    for (const v of values) if (v < -0.4) below++
    return { hist: { layer, curves, lo, hi, top: Math.max(...theory, layer.extent.y?.[1] ?? 0) }, below: below / PATHS }
  }, [state.integrand, sim, spec, tk])

  const tRange = useHeldRange([0, spec.T])
  const hRange = useHeldRange(
    fitOf(
      integrandCurves.flatMap((c) => Array.from(c.y as readonly number[])),
      [0, 1],
    ),
  )
  const runRange = useHeldRange(
    fitOf(
      runningCurves.flatMap((c) => Array.from(c.y as readonly number[])),
      [-1, 1],
    ),
  )
  const valueRange = useHeldRange([hist.lo, hist.hi])
  const densityRange = useHeldRange(niceRange([0, hist.top * 1.04]))

  const buildIntegrand = useCallback(
    (fig: Figure) =>
      cartesian([lines(integrandCurves)], {
        figure: fig,
        x: { label: 't', limits: tRange },
        y: { label: 'h(t)', limits: hRange },
      }),
    [integrandCurves, tRange, hRange],
  )
  const buildRunning = useCallback(
    (fig: Figure) =>
      cartesian([lines(runningCurves)], {
        figure: fig,
        x: { label: 't', limits: tRange },
        y: { label: '∫₀ᵗ h dW', limits: runRange },
      }),
    [runningCurves, tRange, runRange],
  )
  const buildHist = useCallback(
    (fig: Figure) =>
      cartesian([hist.layer, lines(hist.curves)], {
        figure: fig,
        x: { label: '∫ h dW', limits: valueRange },
        y: { label: 'density', limits: densityRange },
      }),
    [hist, valueRange, densityRange],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The distribution of ∫ h dW for different integrands"
      caption="Left-point sums of ∫ h dW over 200 steps, on 4,000 simulated Brownian paths. Top: the integrand h(t); for h = W, the first few sampled paths of W. Middle: the running integral ∫₀ᵗ h dW on the first few paths, as light lines, inside a band of ± 2 standard deviations, sd² = ∫₀ᵗ h(s)² ds (for h = W, t²/2); the paths field sets how many are drawn. Bottom: the histogram of all 4,000 values at the end of the interval against the theory. For a deterministic integrand the integral is Gaussian with variance ∫ h(t)² dt, whatever the integrand's shape. For the integrand h = W, which depends on the path, the integral is ½(W₁² − 1): mean 0 and variance ½ as the isometry says, but skewed, never below −½, and not Gaussian (dashed)."
      controls={
        <>
          <Select
            label="integrand h(t)"
            value={state.integrand}
            options={OPTIONS}
            onChange={(v) => set({ integrand: v })}
          />
          <NumberField
            label="paths"
            value={state.count}
            onChange={(v) => set({ count: v })}
            min={1}
            max={MAX_DRAWN}
            step={1}
            integer
          />
          <NumberField
            label="seed"
            value={state.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={20}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'sample mean', value: formatNumber(sim.mean) },
        { label: 'sample variance', value: formatNumber(sim.variance) },
        { label: '∫ h² dt (theory)', value: formatNumber(spec.variance) },
        ...(state.integrand === 'path'
          ? [{ label: 'share below −0.4 (exact 0.345)', value: formatNumber(below) }]
          : []),
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart aspect={720 / 180} narrowAspect={2.2} build={buildIntegrand} />
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.8} build={buildRunning} />
        <ResponsiveChart aspect={720 / 260} narrowAspect={1.6} build={buildHist} />
      </div>
    </FigureFrame>
  )
}
