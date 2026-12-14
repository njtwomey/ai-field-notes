import { useCallback, useMemo } from 'react'
import { cartesian, type Curve, lines } from 'omai-render/charts'
import { extentOf, type Figure, padRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, useHeldRange } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
import { effectiveSampleSize, splitRhat } from '../../_shared/mcmc'

/** Trace points drawn per chain; longer chains are thinned for drawing only. */
const TRACE_POINTS = 400

/**
 * Several chains, each an AR(1) process x_t = μ + φ (x_{t−1} − μ) + √(1 − φ²) ε_t with stationary distribution
 * N(μ, 1). The chains start at points spread evenly across [−s, s], and the last one can be centred on a different
 * mode μ = δ, standing in for a chain trapped in a second mode.
 */
export function ChainDiagnostics() {
  const t = useTokens()
  const { values, set } = useParams({ chains: 4, phi: 0.9, draws: 1000, spread: 8, offset: 0, seed: 1 })

  const run = useMemo(() => {
    const m = values.chains
    const noise = Math.sqrt(1 - values.phi ** 2)
    // Each chain has its own random stream, so adding a chain leaves the others unchanged.
    const all = Array.from({ length: m }, (_, c) => {
      const g = new Generator(keyFromPath(0, values.seed * 1000 + c))
      const mu = c === m - 1 ? values.offset : 0
      let x = (m === 1 ? 1 : -1 + (2 * c) / (m - 1)) * values.spread
      const out: number[] = []
      for (let t = 0; t < values.draws; t++) {
        x = mu + values.phi * (x - mu) + noise * item(g.normal([]))
        out.push(x)
      }
      return out
    })
    const kept = all.map((c) => c.slice(Math.floor(c.length / 2)))
    return {
      chains: all,
      rhatAll: splitRhat(all),
      rhatKept: splitRhat(kept),
      ess: kept.reduce((a, c) => a + effectiveSampleSize(c), 0),
      keptCount: kept.reduce((a, c) => a + c.length, 0),
    }
  }, [values.chains, values.phi, values.draws, values.spread, values.offset, values.seed])

  const traces = useMemo(() => {
    const stride = Math.max(1, Math.ceil(values.draws / TRACE_POINTS))
    return run.chains.map((c) => {
      const idx: number[] = []
      for (let i = 0; i < c.length; i += stride) idx.push(i)
      return { x: idx.map((i) => i + 1), y: idx.map((i) => c[i]) }
    })
  }, [run, values.draws])

  const xRange = useHeldRange([1, values.draws])
  const yRange = useHeldRange(padRange(extentOf(run.chains.flat()) ?? [-1, 1], 0.04))

  const build = useCallback(
    (fig: Figure) => {
      const many = traces.length > 1
      const others = traces.slice(0, -1)
      const last = traces[traces.length - 1]
      const curves: Curve[] = []
      // The other chains as one curve, broken between chains, so the legend lists them once.
      if (others.length > 0)
        curves.push({
          name: 'other chains',
          x: others.flatMap((c) => [...c.x, NaN]),
          y: others.flatMap((c) => [...c.y, NaN]),
          colour: t.tab0,
          width: 1,
          opacity: 0.45,
        })
      if (last)
        curves.push({
          name: many ? 'last chain (centred at $\\delta$)' : 'chain (centred at $\\delta$)',
          x: last.x,
          y: last.y,
          colour: t.tab1,
          ...(many ? { width: 1, opacity: 0.45 } : { width: 2 }),
        })
      return cartesian([lines(curves)], {
        figure: fig,
        x: { label: 'iteration', limits: xRange },
        y: { label: '$x$', limits: yRange },
      })
    },
    [traces, xRange, yRange, t],
  )

  const tau = (1 + values.phi) / (1 - values.phi)

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Trace plots, split R-hat and effective sample size"
      caption="Several chains whose stationary distribution is $\Gauss(0, 1)$, each with its own random stream, moving with autocorrelation $\phi$ from starts spread evenly across $\pm$ the starting spread. Each chain is a thin line, the last one orange and the others blue; the chains field sets how many run. The first half of each chain is treated as warm-up, and R-hat and the effective sample size (summed over chains) use every chain shown. With large starting spread, R-hat over all draws is far above 1 until the chains forget their starts. Raise $\phi$: the chains mix slowly, the effective sample size falls towards $(\text{draws}/2) \times \text{chains}/\tau$, and R-hat on the kept half rises. Move the last chain to another mode with $\delta$: every chain on its own looks stationary, but the chains disagree and R-hat flags it."
      controls={
        <>
          <NumberField
            label="chains"
            value={values.chains}
            onChange={(v) => set({ chains: v })}
            min={1}
            max={20}
            step={1}
            integer
          />
          <NumberField
            label="autocorrelation $\phi$"
            value={values.phi}
            onChange={(v) => set({ phi: v })}
            min={0}
            max={0.995}
            step={0.005}
          />
          <NumberField
            label="draws per chain"
            value={values.draws}
            onChange={(v) => set({ draws: v })}
            min={100}
            max={4000}
            step={100}
            integer
          />
          <NumberField
            label="starting spread"
            value={values.spread}
            onChange={(v) => set({ spread: v })}
            min={0}
            max={20}
            step={0.5}
          />
          <NumberField
            label="last chain centred at $\delta$"
            value={values.offset}
            onChange={(v) => set({ offset: v })}
            min={0}
            max={3}
            step={0.05}
          />
          <NumberField
            label="random seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={30}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'split R-hat, all draws', value: formatNumber(run.rhatAll) },
        { label: 'split R-hat, second halves', value: formatNumber(run.rhatKept) },
        { label: 'ESS, second halves', value: formatNumber(run.ess) },
        { label: 'kept draws', value: String(run.keptCount) },
        { label: '$\\tau$ in theory', value: formatNumber(tau) },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} build={build} />
    </FigureFrame>
  )
}
