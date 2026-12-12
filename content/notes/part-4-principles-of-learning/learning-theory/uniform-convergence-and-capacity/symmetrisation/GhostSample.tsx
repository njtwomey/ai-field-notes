import { useCallback, useMemo } from 'react'
import { kstwo, normal } from 'omai-engine/dists'
import { Generator, keyFromPath } from 'omai-engine/random'
import { ecdf, type Ecdf } from 'omai-engine/stats'
import { ks2samp, kstest } from 'omai-engine/stats/tests'
import { item, toFlat } from 'omai-engine/tensor'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { twoSampleTail } from '../_shared/kolmogorov-smirnov'

const LO = -3.5
const HI = 3.5
const law = normal(0, 1)
const cdf = (t: number) => item(law.cdf(t))
const GRID = Array.from({ length: 141 }, (_, i) => LO + ((HI - LO) * i) / 140)
const TRUTH = toFlat(law.cdf(GRID))
const fmt = (v: number) => formatNumber(Number(v.toPrecision(3)))

/** The empirical cdf of a sample as a step curve from LO to HI, from the engine's ecdf. */
function steps(F: Ecdf) {
  const v = toFlat(F.quantiles)
  const p = toFlat(F.probabilities)
  const x: number[] = [LO]
  const y: number[] = [0]
  v.forEach((value, i) => {
    x.push(value, value)
    y.push(i === 0 ? 0 : p[i - 1], p[i])
  })
  x.push(HI)
  y.push(1)
  return { x, y }
}

/**
 * Symmetrisation on the class of half-lines: a sample and an independent ghost sample, the largest gap of the sample
 * from the truth and from the ghost, and the exact tail of the first beside twice the exact tail of the second at
 * half the deviation (the ghost-sample lemma's right-hand side).
 */
export function GhostSample() {
  const tk = useTokens()
  const { values, set } = useParams({ m: 50, seed: 1 })
  const { m, seed } = values
  const draws = useMemo(() => {
    const x = toFlat(new Generator(keyFromPath(0, 'symmetrisation', seed, 'sample')).normal([m]))
    const ghost = toFlat(new Generator(keyFromPath(0, 'symmetrisation', seed, 'ghost')).normal([m]))
    const Fx = ecdf(x)
    const Fg = ecdf(ghost)
    return { x, ghost, Fx, Fg, fx: steps(Fx), fg: steps(Fg) }
  }, [m, seed])
  // The largest gaps, where they are reached and their signs: the sample against the truth, and against the ghost.
  const one = useMemo(() => {
    const r = kstest(draws.x, law)
    return { statistic: r.statistic, location: r.statisticLocation, sign: r.statisticSign }
  }, [draws])
  const two = useMemo(() => {
    const r = ks2samp(draws.x, draws.ghost)
    return { statistic: r.statistic, location: r.statisticLocation }
  }, [draws])
  const at = (F: Ecdf, t: number) => toFlat(F.evaluate([t]))[0]
  // A one-sample gap with the empirical cdf below the truth is reached just before the draw.
  const oneTop = one.sign > 0 ? at(draws.Fx, one.location) : cdf(one.location) - one.statistic

  const tails = useMemo(() => {
    const tMax = Math.min(0.9, 6 / Math.sqrt(m))
    const t = Array.from({ length: 60 }, (_, i) => (tMax * (i + 1)) / 60)
    return {
      t,
      direct: toFlat(kstwo(m).sf(t)),
      ghost: t.map((d) => Math.min(1, 2 * twoSampleTail(d / 2, m))),
    }
  }, [m])
  const valid = Math.sqrt(2 / m)
  const tEnd = tails.t[tails.t.length - 1]

  const buildSamples = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true cdf', x: GRID, y: TRUTH, colour: tk.fg, width: 1, opacity: 0.45, dash: 'dashed' },
            { name: 'sample S', x: draws.fx.x, y: draws.fx.y, colour: tk.tab0, width: 2 },
            { name: 'ghost S′', x: draws.fg.x, y: draws.fg.y, colour: tk.tab1, width: 2 },
            {
              name: 'sup gap to the truth',
              x: [one.location, one.location],
              y: [cdf(one.location), oneTop],
              colour: tk.fg,
              width: 3,
            },
            {
              name: 'sup gap to the ghost',
              x: [two.location, two.location],
              y: [at(draws.Fx, two.location), at(draws.Fg, two.location)],
              colour: tk.tab2,
              width: 2,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'sample, ghost and truth',
          x: { label: 'x', limits: [LO, HI] },
          y: { label: 'cumulative probability', limits: [0, 1] },
        },
      ),
    [draws, one, two, oneTop, tk],
  )
  const buildTails = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'P(sup gap to truth ≥ t)', x: tails.t, y: tails.direct, colour: tk.tab0, width: 2 },
            {
              name: '2 P(sup gap to ghost ≥ t/2)',
              x: tails.t,
              y: tails.ghost,
              colour: tk.fg,
              width: 2,
              dash: 'dashed',
            },
            { x: [valid, valid], y: [1e-6, 1], colour: tk.muted, width: 1, opacity: 0.45, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          title: 'tails of the two deviations',
          x: { label: 'deviation t', limits: [0, tEnd] },
          y: { label: 'probability', limits: [1e-6, 1], scale: 'log' },
        },
      ),
    [tails, valid, tEnd, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The ghost sample replaces the truth"
      controls={
        <>
          <NumberField
            label="sample size m"
            value={m}
            onChange={(v) => set({ m: v })}
            min={5}
            max={300}
            integer
            ladder={[20, 50, 200]}
            slider={false}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'sup gap to the truth', value: fmt(one.statistic) },
        { label: 'sup gap to the ghost', value: fmt(two.statistic) },
      ]}
      caption="The class is the half-lines (−∞, t], whose empirical means form the empirical cdf. Left: a sample of m draws from N(0, 1) (slot 0), an independent ghost sample of the same size (slot 1) and the true cdf. The thick segment is the uniform deviation of the sample from the truth; the thin one is its deviation from the ghost, which needs no knowledge of the truth. Right: the exact probability that the first exceeds t (the engine's kolmogorovSf), against the symmetrisation bound, twice the exact probability that the second exceeds t/2 (twoSampleKsSf). The bound holds wherever mt² ≥ 2, right of the thin dashed vertical line, and is loose by roughly a factor of 3 in t."
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={350 / 280} build={buildSamples} />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={350 / 280} build={buildTails} />
      </div>
    </FigureFrame>
  )
}
