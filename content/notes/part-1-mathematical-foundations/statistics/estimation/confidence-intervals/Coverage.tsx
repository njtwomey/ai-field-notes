import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range, unionRange } from 'omai-render/figure'
import { Choice, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { ndtri, stdtr, stdtrit } from 'omai-engine/numerics/special'
import { key, normal } from 'omai-engine/random'
import { item, mean, std, toFlat } from 'omai-engine/tensor'

type Method = 't' | 'z'

const SHOWN = 50
const MU = 0
const SIGMA = 1

const METHODS: { value: Method; label: string }[] = [
  { value: 't', label: 't, n − 1 df' },
  { value: 'z', label: 'normal' },
]

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/**
 * Repeated samples of size n from N(0, 1), each giving an interval x̄ ± q·s/√n. With q from Student's t the long-run
 * coverage equals the nominal level; with the normal quantile and the estimated s it falls short for small n.
 */
export function Coverage() {
  const tk = useTokens()
  const { values: state, set } = useParams({ n: 5, level: 0.95, method: 't' as Method, seed: 1 })

  const result = useMemo(() => {
    const upper = 1 - (1 - state.level) / 2
    const q = item(state.method === 't' ? stdtrit(state.n - 1, upper) : ndtri(upper))
    // One row of n draws per interval; the row means and sample standard deviations (n − 1 in the denominator).
    const samples = normal(key(state.seed), [SHOWN, state.n], { loc: MU, scale: SIGMA })
    const means = toFlat(mean(samples, 1))
    const sds = toFlat(std(samples, 1, { ddof: 1 }))
    const hit: { x: number[]; y: number[] } = { x: [], y: [] }
    const miss: { x: number[]; y: number[] } = { x: [], y: [] }
    let covered = 0
    for (let i = 1; i <= SHOWN; i++) {
      const m = means[i - 1]
      const half = (q * sds[i - 1]) / Math.sqrt(state.n)
      const ok = Math.abs(m - MU) <= half
      if (ok) covered++
      // NaN breaks the line, so one series draws many separate intervals.
      const target = ok ? hit : miss
      target.x.push(i, i, NaN)
      target.y.push(m - half, m + half, NaN)
    }
    // Exact long-run coverage: P(|T| ≤ q) with T ~ t(n − 1), whichever q is used.
    const longRun = 2 * item(stdtr(state.n - 1, q)) - 1
    const curves = [
      { name: 'covers μ', ...hit, colour: tk.tab0 },
      { name: 'misses μ', ...miss, colour: tk.tab1 },
      { name: 'true mean μ', x: [0, SHOWN + 1], y: [MU, MU], colour: tk.tab2, dash: 'dashed' as const },
    ]
    return { curves, covered, longRun, q, ys: [...hit.y, ...miss.y] }
  }, [state.n, state.level, state.method, state.seed, tk])

  const yRange = useHeldRange(niceRange(padRange(extentOf(result.ys.filter(Number.isFinite)) ?? [-1, 1], 0.04)))
  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines(result.curves)], {
        figure: fig,
        x: { label: 'sample', limits: [0, SHOWN + 1] },
        y: { label: 'interval for μ', limits: yRange },
      }),
    [result, yRange],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Fifty intervals from fifty samples"
      caption="Each vertical line is one interval computed from a fresh sample of size n. The procedure covers the true mean in a fixed fraction of samples; any single interval either covers it or does not. With the normal quantile and an estimated standard deviation, the intervals are too narrow when n is small."
      controls={
        <>
          <NumberField
            label="sample size n"
            value={state.n}
            onChange={(v) => set({ n: v })}
            min={2}
            max={50}
            step={1}
            integer
          />
          <NumberField
            label="confidence level"
            value={state.level}
            onChange={(v) => set({ level: v })}
            min={0.5}
            max={0.99}
            step={0.01}
            format={(v) => `${Math.round(100 * v)}%`}
          />
          <Choice label="quantile" value={state.method} options={METHODS} onChange={(v) => set({ method: v })} />
          <NumberField label="seed" value={state.seed} onChange={(v) => set({ seed: v })} min={0} integer />
        </>
      }
      readouts={[
        { label: 'covered here', value: `${result.covered} of ${SHOWN}` },
        { label: 'long-run coverage', value: `${formatNumber(100 * result.longRun)}%` },
        { label: 'quantile q', value: formatNumber(result.q) },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
