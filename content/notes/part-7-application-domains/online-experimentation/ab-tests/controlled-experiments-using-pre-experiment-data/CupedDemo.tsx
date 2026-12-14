import { useCallback, useMemo } from 'react'
import { histogram as binCounts } from 'omai-engine/stats'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, useHeldRange } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, std, toFlat } from 'omai-engine/tensor'

const N = 200
const EXPERIMENTS = 400
const BINS = 31

type Arm = { x: number[]; y: number[] }

/** One arm of standardised users: pre-period X ~ N(0, 1), post-period Y = ρX + √(1 − ρ²)ε + effect. */
function drawArm(g: Generator, rho: number, effect: number): Arm {
  const x: number[] = []
  const y: number[] = []
  const s = Math.sqrt(1 - rho * rho)
  for (let i = 0; i < N; i++) {
    const xi = item(g.normal([]))
    x.push(xi)
    y.push(rho * xi + s * item(g.normal([])) + effect)
  }
  return { x, y }
}

const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length

/** Raw difference in means and the CUPED estimate with θ = cov(X, Y)/var(X) pooled over both arms. */
function estimate(t: Arm, c: Arm) {
  const x = [...t.x, ...c.x]
  const y = [...t.y, ...c.y]
  const mx = mean(x)
  const my = mean(y)
  let sxy = 0
  let sxx = 0
  for (let i = 0; i < x.length; i++) {
    sxy += (x[i] - mx) * (y[i] - my)
    sxx += (x[i] - mx) ** 2
  }
  const theta = sxy / sxx
  const raw = mean(t.y) - mean(c.y)
  return { theta, raw, cuped: raw - theta * (mean(t.x) - mean(c.x)) }
}

/** Density of the values over BINS equal bins of [lo, hi], normalised over all of them (omai's bin counts). */
function histogram(values: number[], lo: number, hi: number) {
  const width = (hi - lo) / BINS
  const counts = toFlat(binCounts(values, { bins: BINS, range: [lo, hi] }).counts)
  return {
    x: counts.map((_, i) => lo + (i + 0.5) * width),
    y: counts.map((n) => n / (values.length * width)),
  }
}

const sd = (v: number[]) => item(std(v, undefined, { ddof: 1 }))

/**
 * CUPED on simulated experiments with 200 users per arm. Left: one experiment's pre-period covariate against the
 * outcome, with a line of slope θ through each arm's means; the CUPED estimate is the vertical gap between the lines.
 * Right: the raw and CUPED estimates over 400 experiments.
 */
export function CupedDemo() {
  const tk = useTokens()
  const { values: state, set } = useParams({ rho: 0.7, effect: 0.1, seed: 1 })

  const r = useMemo(() => {
    const g = new Generator(keyFromPath(0, state.seed * 7919 + Math.round(state.rho * 1000)))
    const shown = { t: drawArm(g, state.rho, state.effect), c: drawArm(g, state.rho, 0) }
    const one = estimate(shown.t, shown.c)
    const raws: number[] = []
    const cupeds: number[] = []
    for (let e = 0; e < EXPERIMENTS; e++) {
      const est = estimate(drawArm(g, state.rho, state.effect), drawArm(g, state.rho, 0))
      raws.push(est.raw)
      cupeds.push(est.cuped)
    }
    const spread = 4.5 * Math.sqrt(2 / N)
    const hr = histogram(raws, state.effect - spread, state.effect + spread)
    const hc = histogram(cupeds, state.effect - spread, state.effect + spread)
    const lineAt = (arm: Arm) => {
      const mx = mean(arm.x)
      const my = mean(arm.y)
      return { x: [-3, 3], y: [my + one.theta * (-3 - mx), my + one.theta * (3 - mx)] }
    }
    const peak = Math.max(...hc.y, ...hr.y)
    return {
      one,
      shown,
      lines: { control: lineAt(shown.c), treatment: lineAt(shown.t) },
      hr,
      hc,
      peak,
      sdRaw: sd(raws),
      sdCuped: sd(cupeds),
    }
  }, [state.rho, state.effect, state.seed])

  const xRange = useHeldRange(fitRange([...r.hr.x, ...r.hc.x, state.effect], [0, 1], 0.04))
  const topRange = useHeldRange([0, r.peak * 1.05])

  const buildScatter = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            {
              name: 'control',
              x: r.shown.c.x,
              y: r.shown.c.y,
              colour: tk.tab0,
              symbol: 'circle',
              size: 6,
              opacity: 0.6,
            },
            {
              name: 'treatment',
              x: r.shown.t.x,
              y: r.shown.t.y,
              colour: tk.tab1,
              symbol: 'rect',
              size: 6,
              opacity: 0.6,
            },
          ]),
          lines([
            { name: 'control, slope $\\theta$', ...r.lines.control, colour: tk.tab0, width: 2 },
            { name: 'treatment, slope $\\theta$', ...r.lines.treatment, colour: tk.tab1, width: 2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'pre-experiment $X$', limits: [-3, 3] },
          y: { label: 'outcome $Y$', limits: [-3.5, 3.5] },
        },
      ),
    [r, tk],
  )
  const buildHist = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'raw difference', x: r.hr.x, y: r.hr.y, colour: tk.tab2, width: 2 },
            { name: 'CUPED', x: r.hc.x, y: r.hc.y, colour: tk.tab3, width: 2 },
            {
              name: 'true effect',
              x: [state.effect, state.effect],
              y: [0, r.peak * 1.05],
              colour: tk.fg,
              width: 2,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'estimated effect', limits: xRange },
          y: { label: 'density over experiments', limits: [0, topRange[1]] },
        },
      ),
    [r, state.effect, xRange, topRange, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="CUPED removes the variance explained by the pre-period"
      caption="Left: one simulated experiment with 200 users per arm. Each point is a user's pre-experiment metric $X$ and in-experiment metric $Y$, both standardised. The raw estimate is the difference in mean $Y$. CUPED draws a line of slope $\theta = \operatorname{cov}(X, Y)/\operatorname{var}(X)$ through each arm's means and reports the vertical gap between them, which corrects for one arm happening to contain heavier users. Right: the two estimators over 400 experiments. Both are centred on the true effect; the CUPED estimates are narrower by the factor $\sqrt{1 - \rho^2}$, where $\rho$ is the correlation of $X$ and $Y$."
      controls={
        <>
          <NumberField
            label="correlation $\rho$ of $X$ and $Y$"
            value={state.rho}
            onChange={(v) => set({ rho: v })}
            min={0}
            max={0.95}
            step={0.05}
          />
          <NumberField
            label="true effect (sd units)"
            value={state.effect}
            onChange={(v) => set({ effect: v })}
            min={0}
            max={0.3}
            step={0.01}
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
        { label: 'this experiment: raw', value: formatNumber(r.one.raw) },
        { label: 'this experiment: CUPED', value: formatNumber(r.one.cuped) },
        { label: 'sd ratio, simulated', value: formatNumber(r.sdCuped / r.sdRaw) },
        { label: '$\\sqrt{1 - \\rho^2}$', value: formatNumber(Math.sqrt(1 - state.rho * state.rho)) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 320} narrowAspect={350 / 320} build={buildScatter} />
        <ResponsiveChart className="min-w-0" aspect={720 / 320} narrowAspect={350 / 320} build={buildHist} />
      </div>
    </FigureFrame>
  )
}
