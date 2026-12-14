import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, useHeldRange } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { Generator, keyFromPath } from 'omai-engine/random'
import { paa, sax, saxMindist, zNormalize } from 'omai-engine/signal'
import { cumsum } from 'omai-engine/tensor'

const N = 64

/** A z-normalised Gaussian random walk of N steps. */
const walk = (seed: number) => Array.from(zNormalize(cumsum(new Generator(keyFromPath(0, seed)).normal([N]))))

/** A series step by step: z-normalise, average into w segments (PAA), and map each mean to a symbol by breakpoint. */
export function SaxExplorer() {
  const t = useTokens()
  const { values, set } = useParams({ w: 8, alphabet: 4, seed: 3 })
  const { w, alphabet, seed } = values

  const r = useMemo(() => {
    const x = walk(seed)
    const y = walk(seed + 100)
    const sx = sax(x, w, alphabet)
    const sy = sax(y, w, alphabet)
    const px = paa(x, w)
    const py = paa(y, w)
    // PAA distance √(n/w) ‖p − q‖: never more than the Euclidean distance between the series.
    const paaDist = Math.sqrt(N / w) * Math.sqrt(px.reduce((s, v, i) => s + (v - py[i]) ** 2, 0))
    const euclid = Math.sqrt(x.reduce((s, v, i) => s + (v - y[i]) ** 2, 0))
    return { x, px, sx, sy, mind: saxMindist(sx.symbols, sy.symbols, sx.breakpoints, N), paaDist, euclid }
  }, [w, alphabet, seed])

  // PAA as a step function: each segment's mean held across its time span (segments of N/w samples).
  const steps = r.px.flatMap((v, i) => [
    [(i * N) / w, v],
    [((i + 1) * N) / w, v],
  ])
  const xRange = useHeldRange([0, N])
  const yRange = useHeldRange(fitRange([...r.x, ...r.sx.breakpoints], [0, 1], 0.04))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'z-normalised series', x: r.x.map((_, i) => i), y: r.x, colour: t.muted },
            { name: 'PAA segment means', x: steps.map((p) => p[0]), y: steps.map((p) => p[1]), colour: t.tab0 },
            ...r.sx.breakpoints.map((c) => ({
              name: 'breakpoints',
              x: [0, N],
              y: [c, c],
              colour: t.tab2,
              dash: 'dashed' as const,
            })),
          ]),
        ],
        { figure: fig, x: { label: '$t$', limits: xRange }, y: { label: '$z$', limits: yRange } },
      ),
    [r, steps, t, xRange, yRange],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="From a series to a word"
      controls={
        <>
          <NumberField
            label="segments $w$"
            value={w}
            onChange={(v) => set({ w: v })}
            min={2}
            max={16}
            step={1}
            integer
          />
          <NumberField
            label="alphabet size $a$"
            value={alphabet}
            onChange={(v) => set({ alphabet: v })}
            min={2}
            max={10}
            step={1}
            integer
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={30} step={1} integer />
        </>
      }
      readouts={[
        { label: 'SAX word', value: r.sx.word },
        { label: "second series' word", value: r.sy.word },
        { label: 'MINDIST', value: formatNumber(r.mind) },
        { label: 'PAA distance', value: formatNumber(r.paaDist) },
        { label: 'Euclidean distance', value: formatNumber(r.euclid) },
      ]}
      caption="The series is z-normalised (grey), averaged over $w$ segments of equal or near-equal length (PAA, blue steps), and each segment mean is mapped to a letter by the breakpoints (dashed) that cut the standard normal into $a$ equally likely regions. The readouts compare a second random series with this one: the distance between their SAX words (MINDIST) never exceeds the distance between their PAA representations, which never exceeds the Euclidean distance between the series. That ordering is the lower-bounding property that makes SAX safe for search."
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.6} build={build} />
    </FigureFrame>
  )
}
