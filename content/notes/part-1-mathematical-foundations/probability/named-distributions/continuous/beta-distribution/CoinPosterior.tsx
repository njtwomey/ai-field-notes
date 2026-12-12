import { useCallback, useMemo, useState } from 'react'
import { Button } from '@/components/ui/button'
import { cartesian, lines } from 'omai-render/charts'
import { type Figure, niceRange, type Range, unionRange } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { beta } from 'omai-engine/dists'
import { key, uniform } from 'omai-engine/random'
import { linspace, toFlat } from 'omai-engine/tensor'

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

const MAX_FLIPS = 1000
// One fixed draw of uniforms: flip i lands heads when u[i] < p, so changing p re-reads the same coin tosses.
const UNIFORMS = toFlat(uniform(key(7), [MAX_FLIPS]))

/** A Beta prior on a coin's bias, updated flip by flip into a Beta posterior. */
export function CoinPosterior() {
  const tk = useTokens()
  const { values: state, set } = useParams({ a: 2, b: 2, p: 0.7 })
  const [n, setN] = useState(0)

  const heads = useMemo(() => UNIFORMS.slice(0, n).filter((u) => u < state.p).length, [n, state.p])
  const tails = n - heads
  const post = { a: state.a + heads, b: state.b + tails }

  const curves = useMemo(() => {
    const grid = linspace(0.002, 0.998, 400)
    const xs = toFlat(grid)
    const prior = toFlat(beta(state.a, state.b).prob(grid))
    const posterior = toFlat(beta(state.a + heads, state.b + tails).prob(grid))
    return { xs, prior, posterior }
  }, [state.a, state.b, heads, tails])

  const [lo, hi] = toFlat(beta(post.a, post.b).ppf([0.025, 0.975]))
  const top = useHeldRange(niceRange([0, Math.max(...curves.prior, ...curves.posterior) * 1.04]))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: `prior Beta(${state.a}, ${state.b})`,
              x: curves.xs,
              y: curves.prior,
              colour: tk.tab0,
              dash: 'dashed',
            },
            { name: 'posterior', x: curves.xs, y: curves.posterior, colour: tk.tab1, area: 0.25 },
          ]),
        ],
        { figure: fig, x: { label: 'bias p', limits: [0, 1] }, y: { label: 'density', limits: top } },
      ),
    [curves, state.a, state.b, top, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Learning a coin's bias"
      caption="The prior (dashed) is Beta(α, β). Each flip adds 1 to α for heads or to β for tails, and the posterior (shaded) narrows around the true bias. A strong prior, with large α and β, needs more flips to move. Drag the vertical line at the true bias p to change it."
      controls={
        <>
          <NumberField label="prior α" value={state.a} onChange={(a) => set({ a })} min={0.5} max={30} step={0.5} />
          <NumberField label="prior β" value={state.b} onChange={(b) => set({ b })} min={0.5} max={30} step={0.5} />
          <NumberField
            label="true bias p"
            value={state.p}
            onChange={(p) => set({ p })}
            min={0.05}
            max={0.95}
            step={0.05}
          />
          <Button variant="outline" size="sm" onClick={() => setN((v) => Math.min(v + 1, MAX_FLIPS))}>
            Flip 1
          </Button>
          <Button variant="outline" size="sm" onClick={() => setN((v) => Math.min(v + 10, MAX_FLIPS))}>
            Flip 10
          </Button>
          <Button variant="outline" size="sm" onClick={() => setN((v) => Math.min(v + 100, MAX_FLIPS))}>
            Flip 100
          </Button>
          <Button variant="outline" size="sm" onClick={() => setN(0)} disabled={n === 0}>
            Reset
          </Button>
        </>
      }
      readouts={[
        { label: 'flips', value: `${n} (${heads} heads, ${tails} tails)` },
        { label: 'posterior', value: `Beta(${formatNumber(post.a)}, ${formatNumber(post.b)})` },
        { label: 'posterior mean', value: formatNumber(post.a / (post.a + post.b)) },
        { label: '95% credible interval', value: `${formatNumber(lo ?? NaN)} to ${formatNumber(hi ?? NaN)}` },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            axis="x"
            value={state.p}
            onChange={(p) => set({ p })}
            min={0.05}
            max={0.95}
            step={0.05}
            label="true bias p"
          />
        }
      />
    </FigureFrame>
  )
}
