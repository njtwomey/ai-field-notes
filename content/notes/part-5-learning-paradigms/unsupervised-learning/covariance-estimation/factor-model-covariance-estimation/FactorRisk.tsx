import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { niceRange, type Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { eigenSpectrum, minimumVarianceWeights, poetCovariance, portfolioRisk } from 'omai-engine/covariance'
import { ledoitWolf } from 'omai-engine/stats'
import { toArray } from 'omai-engine/tensor'
import { eigenvalues, gaussianRows, sampleCovariance, threeFactorModel, type Matrix } from '../_shared/covariance'

const P = 100
const MAX_FACTORS = 10
const MODEL = threeFactorModel(P, 7)
const TRUE_EIG = eigenvalues(MODEL.covariance)
const BEST = minimumVarianceWeights(MODEL.covariance) ?? []
const BEST_RISK = portfolioRisk(BEST, MODEL.covariance)
const RANKS = Array.from({ length: P }, (_, k) => k + 1)
const FACTOR_GRID = Array.from({ length: MAX_FACTORS + 1 }, (_, k) => k)

/** POET with a fixed number of factors and threshold on the sample covariance of n rows (engine `poetCovariance`). */
const poet = (s: Matrix, n: number, factors: number, threshold: number): Matrix =>
  toArray(poetCovariance(s, { covariance: true, n, factors, threshold }).covariance) as Matrix

/** The true risk of the minimum-variance portfolio built from an estimate, over the best possible risk (null if singular). */
function riskRatio(estimate: Matrix): number | null {
  const w = minimumVarianceWeights(estimate)
  return w ? portfolioRisk(w, MODEL.covariance) / BEST_RISK : null
}

/** Positive eigenvalues by rank, for a log axis. */
const positive = (ev: readonly number[]) => {
  const keep = ev.flatMap((v, k) => (v > 1e-8 * ev[0] ? [k] : []))
  return { x: keep.map((k) => k + 1), y: keep.map((k) => ev[k]) }
}

/**
 * Returns of 100 assets from three factors: the eigenvalue spectra of the truth, the sample covariance and POET, and
 * the true risk of the minimum-variance portfolio built from each estimate as the number of POET factors varies.
 */
export function FactorRisk() {
  const t = useTokens()
  const { values, set } = useParams({ n: 60, factors: 3, threshold: 0.5, seed: 1 })
  const { n, factors, threshold, seed } = values

  const sample = useMemo(() => {
    const x = gaussianRows(seed, n, MODEL.covariance)
    const s = sampleCovariance(x)
    const lw = toArray(ledoitWolf(x).covariance) as Matrix
    return { s, spectrum: eigenSpectrum(s), sampleRisk: riskRatio(s), lwRisk: riskRatio(lw) }
  }, [seed, n])
  const curve = useMemo(
    () => FACTOR_GRID.map((k) => riskRatio(poet(sample.s, n, k, threshold))),
    [sample, n, threshold],
  )
  const estimate = useMemo(() => poet(sample.s, n, factors, threshold), [sample, n, factors, threshold])
  const poetEig = useMemo(() => eigenvalues(estimate), [estimate])
  const current = curve[factors] ?? null

  const buildSpectra = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true $\\Sigma$', x: RANKS, y: TRUE_EIG, colour: t.fg, width: 2, dash: 'dashed' },
            { name: 'sample $S$', ...positive(sample.spectrum.eigenvalues), colour: t.tab0, width: 2 },
            { name: `POET, ${factors} factors`, ...positive(poetEig), colour: t.tab1, width: 2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'eigenvalue rank', limits: [1, P] },
          y: { label: 'eigenvalue', scale: 'log', limits: [0.01, 300] },
        },
      ),
    [sample, poetEig, factors, t],
  )

  const finite = curve.flatMap((v, k) => (v === null ? [] : [k]))
  const yTop = niceRange([
    1,
    Math.min(4, Math.max(1.5, ...finite.map((k) => curve[k] ?? 1), sample.lwRisk ?? 1) * 1.05),
  ])[1]
  const buildRisk = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'POET', x: finite, y: finite.map((k) => curve[k] ?? 0), colour: t.tab1, width: 2 },
            ...(sample.lwRisk === null
              ? []
              : [
                  {
                    name: 'Ledoit–Wolf',
                    x: [0, MAX_FACTORS],
                    y: [sample.lwRisk, sample.lwRisk],
                    colour: t.tab2,
                    width: 1.5,
                    dash: 'dotted' as const,
                  },
                ]),
            ...(sample.sampleRisk === null
              ? []
              : [
                  {
                    name: 'sample $S$',
                    x: [0, MAX_FACTORS],
                    y: [sample.sampleRisk, sample.sampleRisk],
                    colour: t.tab0,
                    width: 1.5,
                    dash: 'dashed' as const,
                  },
                ]),
          ]),
          ...(current === null
            ? []
            : [points([{ name: 'current', x: [factors], y: [current], colour: t.fg, symbol: 'diamond', size: 14 }])]),
        ],
        {
          figure: fig,
          x: { label: 'factors kept by POET', limits: [0, MAX_FACTORS] },
          y: { label: 'risk ÷ best possible risk', limits: [1, yTop] },
        },
      ),
    [finite, curve, sample, current, factors, yTop, t],
  )

  const show = (v: number | null) => (v === null ? 'singular' : formatNumber(v))
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A factor model for 100 assets"
      caption={`Daily-style returns of ${P} assets driven by three factors (a market factor and two weaker ones) plus independent noise; $n$ observations. Left: eigenvalues by rank on a log scale for the true covariance (dashed ink), the sample covariance (blue) and POET with $k$ factors (orange); the sample's zero eigenvalues ($n \\le p$) are left out. Right: the true standard deviation of the minimum-variance portfolio computed from each estimate, divided by the best possible, for POET at each $k$ (orange, the current $k$ an ink diamond), the sample covariance (dashed blue) and Ledoit–Wolf shrinkage (dotted green); 1 is perfect. Drag the line labelled $k$ to change the number of factors. The sample covariance is singular until $n$ exceeds $p$.`}
      controls={
        <>
          <NumberField
            label="observations $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={1000}
            step={10}
            integer
            ladder={[60, 120, 500]}
          />
          <NumberField
            label="POET factors $k$"
            value={factors}
            onChange={(v) => set({ factors: v })}
            min={0}
            max={MAX_FACTORS}
            step={1}
            integer
          />
          <NumberField
            label="residual threshold $\tau$"
            value={threshold}
            onChange={(v) => set({ threshold: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'risk ratio: sample S', value: show(sample.sampleRisk) },
        { label: 'risk ratio: Ledoit–Wolf', value: show(sample.lwRisk) },
        { label: `risk ratio: POET, k = ${factors}`, value: show(current) },
        {
          label: 'smallest eigenvalue: true, POET',
          value: `${formatNumber(TRUE_EIG[P - 1])}, ${formatNumber(poetEig[P - 1])}`,
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 360} narrowAspect={350 / 300} build={buildSpectra} />
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 360}
          narrowAspect={350 / 300}
          build={buildRisk}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={factors}
              min={0}
              max={MAX_FACTORS}
              step={1}
              label="$k$"
              onChange={(v) => set({ factors: Math.round(v) })}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
