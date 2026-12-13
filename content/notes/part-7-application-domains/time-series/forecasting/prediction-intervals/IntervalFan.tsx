import { useCallback, useMemo } from 'react'
import { cartesian, type Curve, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { ndtri } from 'omai-engine/numerics/special'
import { item } from 'omai-engine/tensor'

const N_HISTORY = 200
const SHOWN = 40
const H = 20
const N_BOOT = 1000
const N_TRUTH = 2000

type Noise = 'gaussian' | 't3'
type Level = '0.8' | '0.95' | '0.99'
const NOISES: { value: Noise; label: string }[] = [
  { value: 'gaussian', label: 'Gaussian' },
  { value: 't3', label: 'Student t, 3 df' },
]
const LEVELS: { value: Level; label: string }[] = [
  { value: '0.8', label: '80%' },
  { value: '0.95', label: '95%' },
  { value: '0.99', label: '99%' },
]
const PAST = Array.from({ length: SHOWN }, (_, i) => i - SHOWN + 1)
const AHEAD = Array.from({ length: H }, (_, i) => i + 1)
const FUTURE_X = Array.from({ length: H + 1 }, (_, i) => i)

/** Two curves drawn as one, broken by NaN, so they share one legend entry. */
const pair = (x: number[], a: number[], b: number[]) => ({ x: [...x, Number.NaN, ...x], y: [...a, Number.NaN, ...b] })

/** A unit-variance shock: Gaussian, or Student t with 3 degrees of freedom rescaled to variance 1. */
function shock(g: Generator, noise: Noise) {
  const z = item(g.normal([]))
  if (noise === 'gaussian') return z
  const chi2 = item(g.normal([])) ** 2 + item(g.normal([])) ** 2 + item(g.normal([])) ** 2
  return z / Math.sqrt(chi2 / 3) / Math.sqrt(3)
}

function quantile(sorted: number[], p: number) {
  const i = Math.min(sorted.length - 1, Math.max(0, Math.round(p * (sorted.length - 1))))
  return sorted[i]
}

export function IntervalFan() {
  const tk = useTokens()
  const { values, set } = useParams({
    phi: 0.8,
    noise: 'gaussian' as Noise,
    level: '0.95' as Level,
    drawn: 20,
    seed: 2,
  })
  const state = values
  const coverage = Number(state.level)

  const result = useMemo(() => {
    const g = new Generator(keyFromPath(0, state.seed))
    const f = state.phi
    // History of an AR(1) with mean 0 and unit-variance shocks. The shocks double as the fitted residuals, since the
    // model is known here; the bootstrap resamples them.
    const y = [0]
    const resid: number[] = []
    for (let t = 1; t < N_HISTORY; t++) {
      const e = shock(g, state.noise)
      resid.push(e)
      y.push(f * y[t - 1] + e)
    }
    const last = y[N_HISTORY - 1]
    const z = item(ndtri(0.5 + coverage / 2))
    const mean: number[] = []
    const aLo: number[] = []
    const aHi: number[] = []
    for (let h = 1; h <= H; h++) {
      const m = f ** h * last
      const sd = Math.sqrt(f === 0 ? 1 : (1 - f ** (2 * h)) / (1 - f * f))
      mean.push(m)
      aLo.push(m - z * sd)
      aHi.push(m + z * sd)
    }
    const simulate = (draw: () => number, n: number) => {
      const paths: number[][] = Array.from({ length: H }, () => [])
      for (let b = 0; b < n; b++) {
        let v = last
        for (let h = 0; h < H; h++) {
          v = f * v + draw()
          paths[h].push(v)
        }
      }
      return paths
    }
    const boot = simulate(() => resid[Math.floor(item(g.uniform([])) * resid.length)], N_BOOT).map((p) =>
      p.sort((a, b) => a - b),
    )
    const bLo = boot.map((p) => quantile(p, 0.5 - coverage / 2))
    const bHi = boot.map((p) => quantile(p, 0.5 + coverage / 2))
    // Fresh futures from the true process, to measure how often each interval contains the outcome.
    const truth = simulate(() => shock(g, state.noise), N_TRUTH)
    let inA = 0
    let inB = 0
    truth.forEach((p, h) =>
      p.forEach((v) => {
        if (v >= aLo[h] && v <= aHi[h]) inA++
        if (v >= bLo[h] && v <= bHi[h]) inB++
      }),
    )
    return {
      history: y.slice(-SHOWN),
      last,
      resid,
      mean,
      aLo,
      aHi,
      bLo,
      bHi,
      coverA: inA / (N_TRUTH * H),
      coverB: inB / (N_TRUTH * H),
    }
  }, [state.phi, state.seed, state.noise, coverage])

  // Drawn bootstrap futures, separate from the 1000 behind the interval: path k has its own stream, so adding paths
  // leaves the existing ones and the intervals unchanged.
  const futures = useMemo(() => {
    const paths = Array.from({ length: state.drawn }, (_, k) => {
      const g = new Generator(keyFromPath(0, state.seed * 1000 + k))
      let v = result.last
      const y = [v]
      for (let h = 0; h < H; h++) {
        v = state.phi * v + result.resid[Math.floor(item(g.uniform([])) * result.resid.length)]
        y.push(v)
      }
      return y
    })
    return {
      x: paths.flatMap((_, k) => (k === 0 ? FUTURE_X : [Number.NaN, ...FUTURE_X])),
      y: paths.flatMap((p, k) => (k === 0 ? p : [Number.NaN, ...p])),
    }
  }, [result, state.phi, state.seed, state.drawn])

  const many = state.drawn > 1
  const curves = useMemo((): Curve[] => {
    return [
      {
        name: many ? 'bootstrap paths' : 'bootstrap path',
        ...futures,
        colour: tk.tab2,
        ...(many ? { width: 1, opacity: 0.45 } : { width: 2 }),
      },
      { name: 'observed', x: PAST, y: result.history, colour: tk.fg, width: 2 },
      { name: 'point forecast', x: AHEAD, y: result.mean, colour: tk.tab0, width: 2 },
      {
        name: 'analytic Gaussian interval',
        ...pair(AHEAD, result.aLo, result.aHi),
        colour: tk.tab1,
        width: 2,
        dash: 'dashed',
      },
      { name: 'bootstrap interval', ...pair(AHEAD, result.bLo, result.bHi), colour: tk.tab2, width: 2 },
    ]
  }, [result, futures, many, tk])

  const stationarySd = 1 / Math.sqrt(1 - state.phi ** 2)

  const yRange = useHeldRange(
    niceRange(
      padRange(
        extentOf([
          ...result.history,
          ...result.aLo,
          ...result.aHi,
          ...result.bLo,
          ...result.bHi,
          ...futures.y.filter(Number.isFinite),
        ]) ?? [-1, 1],
        0.04,
      ),
    ),
  )
  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'time relative to forecast origin', limits: [-SHOWN + 1, H] },
        y: { label: '$y$', limits: yRange },
      }),
    [curves, yRange],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Prediction intervals for an AR(1)"
      caption="An AR(1) series $y_t = \phi y_{t-1} + \varepsilon_t$ with unit-variance shocks is observed up to time 0 and forecast 20 steps ahead. The analytic interval assumes Gaussian shocks and has half-width $z$ times the standard deviation $\sqrt{(1 - \phi^{2h})/(1 - \phi^2)}$, which grows with $h$ and levels off at the stationary standard deviation. The bootstrap interval simulates 1000 future paths by resampling the model's residuals and takes their quantiles; the light lines are further paths drawn the same way, and the paths slider sets how many. Coverage is measured on 2000 fresh futures from the true process. With Student t shocks the Gaussian interval over-covers at 80% and under-covers at 99%, most clearly at short horizons, where one shock dominates the error; the bootstrap follows the shock distribution."
      controls={
        <>
          <NumberField
            label="AR coefficient $\phi$"
            value={state.phi}
            onChange={(v) => set({ phi: v })}
            min={0}
            max={0.99}
            step={0.01}
            format={(v) => v.toFixed(2)}
          />
          <Choice label="shocks" value={state.noise} options={NOISES} onChange={(v) => set({ noise: v })} />
          <Choice label="nominal coverage" value={state.level} options={LEVELS} onChange={(v) => set({ level: v })} />
          <NumberField
            label="paths"
            value={state.drawn}
            onChange={(v) => set({ drawn: v })}
            min={1}
            max={50}
            step={1}
            integer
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
        { label: 'coverage, analytic', value: `${formatNumber(100 * result.coverA)}%` },
        { label: 'coverage, bootstrap', value: `${formatNumber(100 * result.coverB)}%` },
        { label: 'stationary sd', value: formatNumber(stationarySd) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
