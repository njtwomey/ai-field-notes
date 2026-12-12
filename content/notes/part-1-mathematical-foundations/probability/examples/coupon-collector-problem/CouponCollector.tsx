import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, type Range, unionRange } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

const harmonic = (n: number) => Array.from({ length: n }, (_, k) => 1 / (k + 1)).reduce((a, b) => a + b, 0)

/** Simulates collecting all n coupons many times; compares total and per-stage waits with the geometric-sum answer. */
export function CouponCollector() {
  const tk = useTokens()
  const { values: state, set } = useParams({ n: 10, runs: 2000, seed: 1 })

  const result = useMemo(() => {
    const draws = new Generator(keyFromPath(0, state.seed))
    const uniform = () => item(draws.uniform([]))
    const totals: number[] = []
    const stageSums = new Array<number>(state.n).fill(0)
    const have = new Uint32Array(state.n)
    for (let r = 1; r <= state.runs; r++) {
      let found = 0
      let draws = 0
      let since = 0
      while (found < state.n) {
        draws++
        since++
        const c = Math.floor(uniform() * state.n)
        if (have[c] !== r) {
          have[c] = r
          stageSums[found] += since
          found++
          since = 0
        }
      }
      totals.push(draws)
    }
    const mean = totals.reduce((a, b) => a + b, 0) / state.runs
    const sd = Math.sqrt(totals.reduce((a, t) => a + (t - mean) ** 2, 0) / (state.runs - 1))
    return { totals, mean, sd, stageMeans: stageSums.map((s) => s / state.runs) }
  }, [state.n, state.runs, state.seed])

  const exactMean = state.n * harmonic(state.n)
  const exactSd = Math.sqrt(
    state.n * state.n * Array.from({ length: state.n }, (_, k) => 1 / (k + 1) ** 2).reduce((a, b) => a + b, 0) -
      exactMean,
  )

  const hist = useMemo(() => {
    const max = Math.max(...result.totals)
    const width = Math.max(1, Math.ceil((max - state.n) / 40))
    const bins = Math.floor((max - state.n) / width) + 1
    const counts = new Array<number>(bins).fill(0)
    for (const t of result.totals) counts[Math.floor((t - state.n) / width)]++
    const x = counts.map((_, i) => state.n + i * width + width / 2)
    const y = counts.map((c) => c / (state.runs * width))
    // Bars 0.8 of a bin wide, centred on the bins, as weighted bins with empty gaps between.
    const edges = x.flatMap((c) => [c - 0.4 * width, c + 0.4 * width])
    const weights = y.flatMap((v) => [v, 0]).slice(0, -1)
    const centres = edges.slice(0, -1).map((e, i) => (e + (edges[i + 1] ?? e)) / 2)
    return { centres, edges, weights, top: Math.max(...y), lo: state.n, hi: state.n + bins * width }
  }, [result, state.n, state.runs])

  const stages = useMemo(() => {
    const ks = Array.from({ length: state.n }, (_, k) => k + 1)
    return { ks, exact: ks.map((k) => state.n / (state.n - k + 1)) }
  }, [state.n])

  const drawsRange = useHeldRange(niceRange(extentOf([hist.lo, hist.hi]) ?? [0, 1]))
  const densityRange = useHeldRange(niceRange([0, hist.top * 1.04]))
  const stageRange = useHeldRange(niceRange([1, state.n]))
  const waitRange = useHeldRange(niceRange([0, Math.max(...stages.exact, ...result.stageMeans) * 1.04]))

  const buildTotals = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(hist.centres, { bins: hist.edges, weights: hist.weights, name: 'simulated runs', colour: tk.tab0 }),
          lines([
            {
              name: 'exact mean n·Hₙ',
              x: [exactMean, exactMean],
              y: [0, hist.top],
              dash: 'dashed',
              colour: tk.tab1,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'draws to complete', limits: drawsRange },
          y: { label: 'density', limits: densityRange },
        },
      ),
    [hist, exactMean, drawsRange, densityRange, tk],
  )

  const buildStages = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'exact n / (n − k + 1)', x: stages.ks, y: stages.exact, colour: tk.tab1 }]),
          points([{ name: 'simulated mean wait', x: stages.ks, y: result.stageMeans, colour: tk.tab0 }]),
        ],
        {
          figure: fig,
          x: { label: 'k-th new coupon', limits: stageRange },
          y: { label: 'expected draws', limits: waitRange },
        },
      ),
    [stages, result.stageMeans, stageRange, waitRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Collecting every coupon"
      caption="Left: the distribution of the number of draws needed to collect all n coupons, over many simulated runs, with the exact mean. Right: the wait for the k-th new coupon. Each wait is geometric with success probability (n − k + 1)/n, so the last few coupons take most of the time."
      controls={
        <>
          <NumberField label="coupons n" value={state.n} onChange={(n) => set({ n })} min={2} max={100} integer />
          <NumberField
            label="runs"
            value={state.runs}
            onChange={(runs) => set({ runs })}
            min={200}
            max={10000}
            step={200}
            integer
          />
          <NumberField label="seed" value={state.seed} onChange={(seed) => set({ seed })} min={0} max={30} integer />
        </>
      }
      readouts={[
        { label: 'exact mean n·Hₙ', value: formatNumber(exactMean) },
        { label: 'simulated mean', value: formatNumber(result.mean) },
        { label: 'exact sd', value: formatNumber(exactSd) },
        { label: 'simulated sd', value: formatNumber(result.sd) },
        { label: 'n ln n + γn + 1/2', value: formatNumber(state.n * Math.log(state.n) + 0.5772156649 * state.n + 0.5) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.2} build={buildTotals} />
        <ResponsiveChart aspect={1.2} build={buildStages} />
      </div>
    </FigureFrame>
  )
}
