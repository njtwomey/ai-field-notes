import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, ResponsiveChart, useTokens } from 'omai-render/react'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
import { slotColour } from '../../../_shared/axis-helpers'
import { corrupt, randomPattern } from '../_shared/spins'
import { denseRecall, softmaxUpdate } from './dense'

const N = 100
const TESTS = 20
const NOISE = 0.1
const SIZES = [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 25, 30, 40, 60, 80, 100, 150, 200, 300, 400]

/** Seeded uniform draws. */
function draws(seed: number) {
  const g = new Generator(keyFromPath(0, seed))
  return () => item(g.uniform([]))
}

const MEMORIES: {
  name: string
  slot: number
  recall: (p: Int8Array[], cue: Int8Array, seed: number) => ArrayLike<number>
}[] = [
  {
    name: 'classical, $F(x) = x^2$',
    slot: 0,
    recall: (p, cue, seed) => denseRecall(p, cue, { kind: 'power', n: 2 }, draws(seed)),
  },
  {
    name: 'dense, $F(x) = x^3$',
    slot: 1,
    recall: (p, cue, seed) => denseRecall(p, cue, { kind: 'power', n: 3 }, draws(seed)),
  },
  { name: 'softmax update, $\\beta = 0.1$', slot: 2, recall: (p, cue) => softmaxUpdate(p, cue, 0.1) },
]

const exact = (s: ArrayLike<number>, xi: ArrayLike<number>) => {
  for (let i = 0; i < xi.length; i++) if ((s[i] >= 0 ? 1 : -1) !== xi[i]) return false
  return true
}

/**
 * The fraction of random patterns recalled exactly from a 10%-corrupted cue, against the number of stored patterns,
 * for N = 100 neurons. Computed once in the browser; the classical curve stops once it has reached zero.
 */
export function CapacityCurves() {
  const tk = useTokens()
  const curves = useMemo(
    () =>
      MEMORIES.map((memory) => {
        const x: number[] = []
        const y: number[] = []
        for (const K of SIZES) {
          const draw = draws(K)
          const patterns = Array.from({ length: K }, () => randomPattern(N, draw))
          const tests = Math.min(K, TESTS)
          let ok = 0
          for (let mu = 0; mu < tests; mu++) {
            const cue = corrupt(patterns[mu], NOISE, draws(1000 * K + mu))
            if (exact(memory.recall(patterns, cue, mu + 1), patterns[mu])) ok++
          }
          x.push(Math.log10(K))
          y.push(ok / tests)
          // Past total failure the classical network only gets slower; its curve stays at zero.
          if (ok === 0 && y.length > 3 && y[y.length - 2] === 0) break
        }
        return { x, y }
      }),
    [],
  )
  const build = useCallback(
    (fig: Figure) => {
      const limit = Math.log10(0.138 * N)
      return cartesian(
        [
          lines([
            ...MEMORIES.map((m, k) => ({ name: m.name, ...curves[k], colour: slotColour(tk, m.slot) })),
            { name: '$K = 0.138N$', x: [limit, limit], y: [0, 1], colour: tk.muted, dash: 'dashed' as const },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$\\log_{10} K$ (stored patterns)', limits: [0, Math.log10(400)] },
          y: { label: 'fraction recalled', limits: [0, 1.05] },
        },
      )
    },
    [curves, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Capacity: classical against dense memories"
      caption={
        <>
          N = 100 neurons store K random ±1 patterns. Each point is the fraction of {TESTS} patterns recalled exactly
          from a cue with 10% of its entries flipped. The x-axis is log₁₀ K. The classical network fails near K = 0.138N
          ≈ 14. The cubic dense memory recalls every tested pattern up to K = 200 and 80% to 90% of them at K = 300 and
          400; one softmax update recalls them all for every K shown, beyond the number of neurons.
        </>
      }
      readouts={[{ label: 'neurons $N$', value: String(N) }]}
    >
      <div role="img" aria-label="Fraction of patterns recalled against the number stored, for three memories">
        <ResponsiveChart className="min-w-0" aspect={2.6} narrowAspect={1.4} build={build} />
      </div>
    </FigureFrame>
  )
}
