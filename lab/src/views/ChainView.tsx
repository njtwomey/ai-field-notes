import { useCallback, useMemo, useState } from 'react'
import { autocorrelation, ess, mcse, rhat } from 'omai-engine/sampling'
import { quantile } from 'omai-engine/stats'
import { cumsum, div, linspace, tensor, toFlat, type Tensor } from 'omai-engine/tensor'
import { cartesian, histogram, lines, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { Controls, Readouts, ResponsiveChart, Select, useTokens } from 'omai-render/react'
import { classColour } from './ClassLegend'
import { formatValue } from './format'
import { registerView } from './registry'

export type ChainPanelProps = {
  /** MCMC draws: m chains × n draws × d parameters, or m × n for one parameter. */
  draws: Tensor
  /** Parameter names (default x₀, x₁, …). */
  names?: readonly string[]
  /** Step number of each draw (default 1 … n). */
  steps?: readonly number[]
  /** The target's marginal density of parameter k, drawn over the histogram. */
  density?: (x: number, k: number) => number
  /** True marginal means, drawn on the running-mean panel. */
  means?: readonly number[]
  /** Largest ACF lag. Default min(n − 1, 60). */
  maxLag?: number
  /** Most chains drawn in the trace and running-mean panels. Default 8. */
  maxChains?: number
}

const CHAIN_TITLE = 'Chains, their histogram, autocorrelation and running means'

/** Each of the four panels is half the figure wide, at aifn's default plot height (280 px). */
const ASPECT = 360 / 280

const f3 = (v: number) => formatValue(Number(v.toPrecision(3)))

/**
 * MCMC output for one parameter at a time: trace plots of every chain, a histogram of the pooled draws (a density over
 * every draw, against the target's marginal when given), each chain's autocorrelation function, and each chain's
 * running (cumulative) mean. Readouts give the bulk and tail ESS, the rank-normalised split R̂ and the MCSE of the
 * mean, all from omai-engine's `sampling` diagnostics.
 */
export function ChainPanel({ draws, names, steps, density, means, maxLag, maxChains = 8 }: ChainPanelProps) {
  const t = useTokens()
  const m = draws.shape[0] ?? 1
  const n = draws.shape[1] ?? 0
  const d = draws.shape[2] ?? 1
  const [k, setK] = useState(0)
  const param = Math.min(k, d - 1)
  const label = names?.[param] ?? `x${param}`

  const chains = useMemo(() => {
    const flat = toFlat(draws)
    return Array.from({ length: m }, (_, j) =>
      Array.from({ length: n }, (_, i) => flat[(j * n + i) * d + param] ?? Number.NaN),
    )
  }, [draws, m, n, d, param])

  const view = useMemo(() => {
    const xs = steps ? [...steps] : Array.from({ length: n }, (_, i) => i + 1)
    const shown = chains.slice(0, maxChains)
    const pooled = chains.flat()
    const lo = quantile(pooled, 0.002)
    const hi = quantile(pooled, 0.998)
    const grid = density ? toFlat(linspace(lo, hi, 201)) : null
    const lags = Math.min(maxLag ?? 60, n - 1)
    const counts = tensor(Array.from({ length: n }, (_, i) => i + 1))
    return {
      xs,
      shown,
      pooled,
      range: [lo, hi] as [number, number],
      // Each draw weighs 1 / (N × bin width), so the bars are a density over every draw (the tails beyond the
      // 0.2% and 99.8% quantiles fall outside the bins and still count in N).
      weight: 1 / (pooled.length * ((hi - lo) / 50 || 1)),
      target: grid && density ? { x: grid, y: grid.map((x) => density(x, param)) } : null,
      acf: shown.map((c) => toFlat(autocorrelation(c)).slice(0, lags + 1)),
      running: shown.map((c) => toFlat(div(cumsum(tensor(c)), counts))),
      diag: {
        bulk: ess(chains),
        tail: ess(chains, { method: 'tail' }),
        rhat: rhat(chains),
        mcse: mcse(chains),
      },
    }
  }, [chains, steps, n, maxChains, density, param, maxLag])

  const width = m > 1 ? 1 : 1.5
  const opacity = m > 1 ? 0.8 : 1
  const trueMean = means?.[param]
  const buildTrace = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            view.shown.map((c, j) => ({
              name: `chain ${j}`,
              x: view.xs,
              y: c,
              colour: classColour(t, j),
              width,
              opacity,
            })),
          ),
        ],
        { figure: fig, legend: false, x: { label: 'step' }, y: { label } },
      ),
    [view, t, label, width, opacity],
  )
  const buildHist = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(view.pooled, {
            bins: 50,
            range: view.range,
            weights: view.pooled.map(() => view.weight),
            name: 'draws',
            colour: t.tab0,
            opacity: 0.6,
          }),
          ...(view.target ? [lines([{ name: 'target', x: view.target.x, y: view.target.y, colour: t.fg }])] : []),
        ],
        { figure: fig, legend: view.target !== null, x: { label }, y: { label: 'density' } },
      ),
    [view, t, label],
  )
  const buildAcf = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            view.acf.map((y, j) => ({
              name: `chain ${j}`,
              x: y.map((_, i) => i),
              y,
              colour: classColour(t, j),
              width,
              opacity,
            })),
          ),
          referenceLines({ y: [0] }, { colour: t.muted }),
        ],
        { figure: fig, legend: false, x: { label: 'lag' }, y: { label: 'autocorrelation' } },
      ),
    [view, t, width, opacity],
  )
  const buildRunning = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            view.running.map((y, j) => ({
              name: `chain ${j}`,
              x: view.xs,
              y,
              colour: classColour(t, j),
              width,
              opacity,
            })),
          ),
          ...(trueMean === undefined
            ? []
            : [
                referenceLines(
                  { y: [{ value: trueMean, label: 'true mean' }] },
                  { colour: t.fg, dash: 'dashed' as const },
                ),
              ]),
        ],
        { figure: fig, legend: false, x: { label: 'step' }, y: { label: `running mean of ${label}` } },
      ),
    [view, t, label, trueMean, width, opacity],
  )
  const options = Array.from({ length: d }, (_, i) => ({ value: String(i), label: names?.[i] ?? `x${i}` }))
  return (
    <div className="flex min-w-0 flex-col gap-3">
      {d > 1 && (
        <Controls>
          <Select label="parameter" value={String(param)} onChange={(v) => setK(Number(v))} options={options} />
        </Controls>
      )}
      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        <ResponsiveChart aspect={ASPECT} build={buildTrace} group="chain-panel" />
        <ResponsiveChart aspect={ASPECT} build={buildHist} />
        <ResponsiveChart aspect={ASPECT} build={buildAcf} />
        <ResponsiveChart aspect={ASPECT} build={buildRunning} group="chain-panel" />
      </div>
      <Readouts
        items={[
          { label: `${m} × ${n} draws; bulk ESS`, value: f3(view.diag.bulk) },
          { label: 'tail ESS', value: f3(view.diag.tail) },
          { label: 'R̂ (rank-normalised split)', value: f3(view.diag.rhat) },
          { label: 'MCSE of the mean', value: f3(view.diag.mcse) },
        ]}
      />
    </div>
  )
}

// MCMC draws are a plain tensor (m × n × d); the view is drawn when asked for by key ('chains/diagnostics').
registerView<Tensor>({
  key: 'chains/diagnostics',
  kind: 'chains',
  description: 'MCMC chains: traces, pooled histogram, autocorrelation and running means, with ESS, split R̂ and MCSE.',
  title: () => CHAIN_TITLE,
  render: (draws) => <ChainPanel draws={draws} />,
})
