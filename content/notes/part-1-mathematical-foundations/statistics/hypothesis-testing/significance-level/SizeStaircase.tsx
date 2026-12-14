import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { binomial } from 'omai-engine/dists'
import { toFlat } from 'omai-engine/tensor'

/** P(S ≥ k) for S ~ Binomial(n, p), at every k = 0, …, n (one vector call). */
const binomialUppers = (n: number, p: number) =>
  toFlat(binomial(n, p).sf(Array.from({ length: n + 1 }, (_, k) => k - 1)))

/** The smallest count c whose upper tail P(S ≥ c) under a fair coin is at most α, with that tail. */
function critical(n: number, alpha: number): { c: number; size: number } {
  const uppers = binomialUppers(n, 0.5)
  let c = 0
  while ((uppers[c] ?? 0) > alpha) c++
  return { c, size: uppers[c] ?? 0 }
}

const N_MAX = 100

/** An upper axis limit that grows with the data and never shrinks. */
function useHeldTop(peak: number): number {
  const [held, setHeld] = useState(peak)
  if (peak > held) setHeld(peak)
  return Math.max(held, peak)
}

/** Attained size of the exact one-sided binomial test of a fair coin, H₁: p > 1/2, for every n up to N_MAX. */
export function SizeStaircase() {
  const tokens = useTokens()
  const { values, set } = useParams({ alpha: 0.05, n: 20 })

  const result = useMemo(() => {
    const ns = Array.from({ length: N_MAX - 4 }, (_, i) => i + 5)
    const sizes = ns.map((m) => critical(m, values.alpha).size)
    return { ns, sizes, c: critical(values.n, values.alpha).c, size: sizes[values.n - 5] ?? 0 }
  }, [values.alpha, values.n])

  const top = useHeldTop(Math.max(values.alpha, ...result.sizes))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'attained size', x: result.ns, y: result.sizes, colour: tokens.tab0 },
            {
              name: 'nominal α',
              x: [5, N_MAX],
              y: [values.alpha, values.alpha],
              colour: tokens.tab1,
              dash: 'dashed',
            },
          ]),
          points([{ name: 'selected n', x: [values.n], y: [result.size], colour: tokens.fg, size: 9 }]),
        ],
        {
          figure: fig,
          x: { label: 'tosses n', limits: [0, N_MAX + 5] },
          y: { label: 'P(reject | H₀)', limits: [0, top * 1.08] },
        },
      ),
    [result, values.alpha, values.n, top, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The size of an exact test is a staircase"
      caption="An exact test of a fair coin rejects when the number of heads reaches a critical count $c$. Only whole counts are possible, so the probability of rejecting a true null, the attained size, jumps with $n$ and stays at or below the nominal level $\alpha$ (dashed). The ink point marks the chosen $n$."
      controls={
        <>
          <NumberField
            label="nominal level α"
            value={values.alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.01}
            max={0.1}
            step={0.005}
          />
          <NumberField
            label="tosses n"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={5}
            max={N_MAX}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'critical count c', value: result.c },
        { label: 'attained size', value: formatNumber(result.size) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
