import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { type Figure, niceRange, type Range, unionRange } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { normal } from 'omai-engine/dists'
import { trapezoid } from 'omai-engine/numerics/quadrature'
import { Generator, keyFromPath } from 'omai-engine/random'
import { ndtr } from 'omai-engine/numerics/special'
import { div, item, linspace, square, toFlat } from 'omai-engine/tensor'

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

const N = 1000
const XS = toFlat(linspace(-4, 8, 481))
const TARGET = normal(0, 1)
const TARGET_DENSITY = toFlat(TARGET.prob(XS))

/**
 * Importance sampling for the tail probability P(X > t), X ~ N(0, 1), with a Gaussian proposal N(m, s²). The exact
 * per-sample variance ∫_t^∞ p²/q dx − P² is integrated on a grid; it is infinite when s² ≤ 1/2, because p²/q then grows
 * in the tail.
 */
export function ImportanceTail() {
  const tk = useTokens()
  const { values: state, set } = useParams({ t: 3, m: 3, s: 1, seed: 1 })

  const r = useMemo(() => {
    const proposal = normal(state.m, state.s)
    const truth = 1 - item(ndtr(state.t))
    let second = Infinity
    if (state.s ** 2 > 0.5) {
      // ∫_t^∞ p²/q dx by the trapezoid rule on [t, t + 20].
      const grid = linspace(state.t, state.t + 20, 4001)
      const ratio = div(square(TARGET.prob(grid)), proposal.prob(grid))
      second = item(trapezoid(ratio, { dx: 20 / 4000 }))
    }
    const varIs = second - truth ** 2
    const varNaive = truth * (1 - truth)
    // One simulated run of N draws from the proposal, weighted by p/q.
    const g = new Generator(keyFromPath(0, state.seed))
    const draws = g.normal([N], state.m, state.s)
    const xs = toFlat(draws)
    const ws = toFlat(div(TARGET.prob(draws), proposal.prob(draws)))
    let sumFw = 0
    let sumW = 0
    let sumW2 = 0
    ws.forEach((w, i) => {
      if ((xs[i] ?? -Infinity) > state.t) sumFw += w
      sumW += w
      sumW2 += w * w
    })
    return {
      truth,
      relNaive: Math.sqrt(varNaive / N) / truth,
      relIs: Math.sqrt(Math.max(varIs, 0) / N) / truth,
      ratio: varNaive / varIs,
      estimate: sumFw / N,
      ess: (sumW * sumW) / sumW2,
    }
  }, [state.t, state.m, state.s, state.seed])

  const curves = useMemo(() => {
    const tailMass = 1 - item(ndtr(state.t))
    return {
      proposal: toFlat(normal(state.m, state.s).prob(XS)),
      optimal: XS.map((x, i) => (x > state.t ? (TARGET_DENSITY[i] ?? 0) / tailMass : 0)),
    }
  }, [state.t, state.m, state.s])

  const infinite = !Number.isFinite(r.ratio) || r.ratio <= 0
  const yRange = useHeldRange(niceRange([0, Math.max(...TARGET_DENSITY, ...curves.proposal, ...curves.optimal) * 1.04]))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'target p = N(0, 1)', x: XS, y: TARGET_DENSITY, colour: tk.tab0 },
            { name: 'proposal q', x: XS, y: curves.proposal, colour: tk.tab1, area: 0.25 },
            { name: 'optimal proposal ∝ f p', x: XS, y: curves.optimal, colour: tk.tab2, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [-4, 8] }, y: { label: 'density', limits: yRange } },
      ),
    [curves, yRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Importance sampling a tail probability"
      caption={`The target is X ~ N(0, 1) and the quantity is P(X > t); drag the threshold or use its slider. Plain Monte Carlo sees the tail only through the few samples that land there. The proposal q = N(m, s²) puts samples in the tail and each is weighted by p/q. Readouts use N = ${N}. Moving m near t cuts the relative error by an order of magnitude. Shrinking s below 1/√2 ≈ 0.71 makes the variance infinite: the weights p/q then grow without bound in the far tail, although a single run can still look accurate. The effective sample size judges q as an approximation to p, not to the optimal proposal, so it is small exactly when the tail estimate is good.`}
      controls={
        <>
          <NumberField label="threshold t" value={state.t} onChange={(t) => set({ t })} min={1} max={5} step={0.05} />
          <NumberField
            label="proposal mean m"
            value={state.m}
            onChange={(m) => set({ m })}
            min={-1}
            max={6}
            step={0.05}
          />
          <NumberField
            label="proposal standard deviation s"
            value={state.s}
            onChange={(s) => set({ s })}
            min={0.4}
            max={3}
            step={0.05}
          />
          <NumberField
            label="random seed"
            value={state.seed}
            onChange={(seed) => set({ seed })}
            min={1}
            max={30}
            integer
          />
        </>
      }
      readouts={[
        { label: 'P(X > t)', value: r.truth.toExponential(3) },
        { label: 'IS estimate, one run', value: r.estimate.toExponential(3) },
        { label: 'relative error, plain MC', value: formatNumber(r.relNaive) },
        { label: 'relative error, IS', value: infinite ? '∞' : formatNumber(r.relIs) },
        { label: 'variance ratio', value: infinite ? '0' : formatNumber(r.ratio) },
        { label: 'ESS of the weights', value: formatNumber(r.ess) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            axis="x"
            value={state.t}
            onChange={(t) => set({ t })}
            min={1}
            max={5}
            step={0.05}
            label="threshold t"
          />
        }
      />
    </FigureFrame>
  )
}
