import { useCallback, useMemo, useState } from 'react'
import { kstwo, normal } from 'omai-engine/dists'
import { Generator, keyFromPath } from 'omai-engine/random'
import { ecdf, hoeffdingBound } from 'omai-engine/stats'
import { kstest } from 'omai-engine/stats/tests'
import { item, toFlat } from 'omai-engine/tensor'
import { band, cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const LO = -3.5
const HI = 3.5
const law = normal(0, 1)
const cdf = (t: number) => item(law.cdf(t))
const GRID = Array.from({ length: 141 }, (_, i) => LO + ((HI - LO) * i) / 140)
const TRUTH = toFlat(law.cdf(GRID))
const fmt = (v: number) => formatNumber(Number(v.toPrecision(3)))

/**
 * The empirical cdf of m standard normal draws against the true cdf: the largest gap (the uniform deviation over all
 * half-lines), the gap at one draggable point, the exact 1 − δ band, and the exact tail of the largest gap beside the
 * DKW bound 2 exp(−2 m t²).
 */
export function EcdfBand() {
  const tk = useTokens()
  const { values, set } = useParams({ m: 50, delta: 0.05, seed: 1 })
  const { m, delta, seed } = values
  const [t0, setT0] = useState(-0.8)

  const sample = useMemo(() => toFlat(new Generator(keyFromPath(0, 'dkw', 'sample', seed)).normal([m])), [m, seed])
  const F = useMemo(() => ecdf(sample), [sample])
  const steps = useMemo(() => {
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
  }, [F])
  // The largest gap D, where it is reached and whether the empirical cdf is above (+1) or below (−1) the truth there.
  const ks = useMemo(() => {
    const r = kstest(sample, law)
    return { statistic: r.statistic, location: r.statisticLocation, sign: r.statisticSign }
  }, [sample])
  // The exact law of D for m draws (kstwo).
  const exact = useMemo(() => kstwo(m), [m])
  const half = useMemo(() => item(exact.isf(delta)), [exact, delta])
  const truth = TRUTH
  const bandLow = useMemo(() => truth.map((v) => Math.max(0, v - half)), [truth, half])
  const bandHigh = useMemo(() => truth.map((v) => Math.min(1, v + half)), [truth, half])
  const atT0 = toFlat(F.evaluate([t0]))[0]
  const atSup = toFlat(F.evaluate([ks.location]))[0]
  // The sup is approached from the left at a draw when the empirical cdf is below the truth there.
  const supEcdf = ks.sign > 0 ? atSup : cdf(ks.location) - ks.statistic

  const tails = useMemo(() => {
    const tMax = Math.min(0.9, 2.6 / Math.sqrt(m))
    const t = Array.from({ length: 60 }, (_, i) => (tMax * (i + 1)) / 60)
    return { t, exact: toFlat(exact.sf(t)), dkw: t.map((d) => hoeffdingBound(m, d)) }
  }, [m, exact])
  const pExact = item(exact.sf(ks.statistic))
  const pDkw = hoeffdingBound(m, ks.statistic)

  const tEnd = tails.t[tails.t.length - 1]
  const buildCdf = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: `exact ${Math.round((1 - delta) * 100)}% band`,
              x: GRID,
              lower: bandLow,
              upper: bandHigh,
              colour: tk.tab2,
              opacity: 0.2,
            },
          ]),
          lines([
            { name: 'true cdf $F$', x: GRID, y: truth, colour: tk.fg, width: 1, opacity: 0.45, dash: 'dashed' },
            { name: 'empirical cdf', x: steps.x, y: steps.y, colour: tk.tab0, width: 2 },
            {
              name: 'largest gap $D$',
              x: [ks.location, ks.location],
              y: [cdf(ks.location), supEcdf],
              colour: tk.fg,
              width: 3,
            },
            { name: 'gap at $t$', x: [t0, t0], y: [cdf(t0), atT0], colour: tk.tab1, width: 2 },
          ]),
        ],
        {
          figure: fig,
          title: `$m$ = ${m}`,
          x: { label: '$x$', limits: [LO, HI] },
          y: { label: 'cumulative probability', limits: [0, 1] },
        },
      ),
    [delta, bandLow, bandHigh, truth, steps, ks, supEcdf, t0, atT0, m, tk],
  )
  const buildTails = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'exact', x: tails.t, y: tails.exact, colour: tk.tab0, width: 2 },
            { name: 'DKW bound $2e^{-2mt^2}$', x: tails.t, y: tails.dkw, colour: tk.fg, width: 2, dash: 'dashed' },
            { x: [0, tEnd], y: [delta, delta], colour: tk.muted, width: 1, opacity: 0.45, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          title: 'tail of the largest gap',
          x: { label: 'deviation $t$', limits: [0, tEnd] },
          y: { label: '$P(\\sup$ gap $\\geq t)$', limits: [1e-4, 1], scale: 'log' },
        },
      ),
    [tails, tEnd, delta, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The empirical cdf converges uniformly"
      controls={
        <>
          <NumberField
            label="sample size $m$"
            value={m}
            onChange={(v) => set({ m: v })}
            min={5}
            max={2000}
            integer
            ladder={[10, 50, 200, 1000]}
          />
          <NumberField
            label="$\delta$"
            value={delta}
            onChange={(v) => set({ delta: v })}
            min={0.001}
            max={0.5}
            ladder={[0.01, 0.05, 0.1]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={[
        { label: 'largest gap $D$', value: fmt(ks.statistic) },
        { label: 'gap at the handle', value: fmt(Math.abs(atT0 - cdf(t0))) },
        { label: 'exact $1 - \\delta$ half-width', value: fmt(half) },
        { label: '$P(D \\geq$ observed), exact', value: fmt(pExact) },
        { label: 'DKW bound on it', value: fmt(pDkw) },
      ]}
      caption="Left: $m$ draws from $\mathcal{N}(0, 1)$, their empirical cdf (blue), the true cdf (ink dashed) and the green band that contains the empirical cdf everywhere with probability $1 - \delta$, from the exact law of the largest gap (the engine's kolmogorovNull). The thick ink segment is the largest gap $D$, the uniform deviation over every half-line $(-\infty, t]$; the thin orange one is the gap at the point $t$, which can be dragged. Right: the probability that the largest gap reaches $t$, exactly (blue; the engine's kolmogorovSf) and as bounded by Dvoretzky, Kiefer, Wolfowitz and Massart, $2\exp(-2mt^2)$ (ink dashed; the engine's tailBounds; the same expression as Hoeffding's bound for one fixed $t$). The two curves nearly coincide in the tail, so the uniform bound costs almost nothing over the pointwise one."
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 280}
          narrowAspect={350 / 280}
          build={buildCdf}
          overlay={
            <DraggableLine
              colour={tk.tab3}
              axis="x"
              value={t0}
              onChange={(v) => setT0(Math.max(LO, Math.min(HI, v)))}
              min={LO}
              max={HI}
              label="$t$"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={350 / 280} build={buildTails} />
      </div>
    </FigureFrame>
  )
}
