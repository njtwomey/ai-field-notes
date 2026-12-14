import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import { niceRange, type Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { bbpThreshold, eigenSpectrum, spikedEigenvalueLimit, spikedEigenvectorOverlap } from 'omai-engine/covariance'
import { marchenkoPastur, marchenkoPasturEdges } from 'omai-engine/dists'
import { linspace, toFlat } from 'omai-engine/tensor'
import { sampleCovariance, standardNormalRows } from '../_shared/covariance'

const BINS = 40

/**
 * The eigenvalues of a sample covariance of pure noise with one spike: n rows of p independent N(0, 1) entries, the
 * first coordinate scaled to variance ℓ. Histogram against the Marchenko–Pastur density, and the sorted eigenvalues
 * against the population ones and the Marchenko–Pastur quantiles.
 */
export function EigenvalueSpread() {
  const t = useTokens()
  const { values, set } = useParams({ n: 300, p: 150, spike: 4, seed: 1 })
  const { n, p, spike, seed } = values
  const ratio = p / n

  const noise = useMemo(() => standardNormalRows(seed, n, p), [seed, n, p])
  const spectrum = useMemo(() => {
    const root = Math.sqrt(spike)
    const x = noise.map((row) => row.map((v, j) => (j === 0 ? v * root : v)))
    const { eigenvalues, eigenvectors } = eigenSpectrum(sampleCovariance(x, true))
    return { eigenvalues, overlap: eigenvectors[0][0] ** 2 }
  }, [noise, spike])
  const ev = spectrum.eigenvalues
  const nonzero = useMemo(() => ev.filter((v) => v > 1e-9 * ev[0]), [ev])

  const law = useMemo(() => {
    const mp = marchenkoPastur(ratio)
    const { lower, upper } = marchenkoPasturEdges(ratio)
    const x = toFlat(linspace(lower, upper, 201))
    const density = toFlat(mp.prob(x))
    // Quantiles of the law at the mid-ranks: where the k-th largest of p eigenvalues should fall.
    const ranks = Array.from({ length: p }, (_, k) => k + 1)
    const quantiles = toFlat(mp.ppf(ranks.map((k) => 1 - (k - 0.5) / p)))
    return { lower, upper, x, density, ranks, quantiles }
  }, [ratio, p])
  const limit = spikedEigenvalueLimit(spike, ratio)
  const threshold = bbpThreshold(ratio)
  const predictedOverlap = spikedEigenvectorOverlap(spike, ratio)

  const xRange = useHeldRange(niceRange([0, Math.max(law.upper * 1.1, ev[0] * 1.05, spike * 1.05)]), `${n}-${p}`)
  const width = xRange[1] / BINS
  const edges = Array.from({ length: BINS + 1 }, (_, k) => k * width)
  const peak = Math.max(...law.density.filter(Number.isFinite), 0.5)
  const yRange = useHeldRange(niceRange([0, peak * 1.25]), `${n}-${p}`)

  const buildHistogram = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(nonzero.length > 0
            ? [
                histogram(nonzero, {
                  bins: edges,
                  weights: nonzero.map(() => 1 / (p * width)),
                  name: 'sample eigenvalues',
                  colour: t.tab0,
                  opacity: 0.55,
                }),
              ]
            : []),
          lines([
            { name: 'Marchenko–Pastur density', x: law.x, y: law.density, colour: t.tab1, width: 2 },
            {
              name: 'predicted spike eigenvalue',
              x: [limit, limit],
              y: [0, yRange[1]],
              colour: t.muted,
              width: 1.5,
              dash: 'dashed',
            },
          ]),
          points([
            { name: 'largest sample eigenvalue', x: [ev[0]], y: [0], colour: t.fg, symbol: 'diamond', size: 14 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'eigenvalue', limits: xRange },
          y: { label: 'density', limits: yRange },
        },
      ),
    [nonzero, edges, p, width, law, limit, ev, xRange, yRange, t],
  )

  const population = law.ranks.map((k) => (k === 1 ? Math.max(spike, 1) : k === p && spike < 1 ? spike : 1))
  const buildRanks = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'population', x: law.ranks, y: population, colour: t.fg, width: 2, dash: 'dashed' },
            { name: 'Marchenko–Pastur quantiles', x: law.ranks, y: law.quantiles, colour: t.tab1, width: 2 },
            { name: 'sample', x: law.ranks, y: ev, colour: t.tab0, width: 2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'rank', limits: [1, p] },
          y: { label: 'eigenvalue', limits: xRange },
        },
      ),
    [law, population, ev, p, xRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Sample eigenvalues of pure noise, and one spike"
      caption={`Rows of $p$ independent standard normal variables, the first scaled to variance $\\ell$; every other population eigenvalue is 1. Left: the histogram of the sample covariance eigenvalues (blue; zero eigenvalues left out when $p > n$) against the Marchenko–Pastur density for $\\gamma = p/n$ (orange), and the largest sample eigenvalue as an ink diamond. Right: the sample eigenvalues sorted (blue), against the population values (dashed ink) and the Marchenko–Pastur quantiles (orange). Drag the line labelled $\\ell$ to move the spike: above the threshold $1 + \\sqrt{\\gamma}$ its eigenvalue leaves the bulk near the dashed grey prediction $\\ell(1 + \\gamma/(\\ell - 1))$; below it the spike is lost in the bulk.`}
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
            ladder={[100, 300, 1000]}
          />
          <NumberField
            label="variables $p$"
            value={p}
            onChange={(v) => set({ p: v })}
            min={10}
            max={300}
            step={10}
            integer
            ladder={[30, 150, 300]}
          />
          <NumberField
            label="spike $\ell$"
            value={spike}
            onChange={(v) => set({ spike: v })}
            min={0.2}
            max={12}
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
        { label: 'γ = p/n', value: formatNumber(ratio) },
        { label: 'bulk edges', value: `${formatNumber(law.lower)}, ${formatNumber(law.upper)}` },
        {
          label: 'sample range',
          value: `${formatNumber(nonzero[nonzero.length - 1] ?? 0)}, ${formatNumber(ev[0])}`,
        },
        { label: 'spike threshold 1 + √γ', value: formatNumber(threshold) },
        { label: 'top eigenvalue: sample, predicted', value: `${formatNumber(ev[0])}, ${formatNumber(limit)}` },
        {
          label: 'cos² to spike: sample, predicted',
          value: `${formatNumber(spectrum.overlap)}, ${formatNumber(predictedOverlap)}`,
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 320}
          narrowAspect={350 / 300}
          build={buildHistogram}
          overlay={
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={spike}
              min={0.2}
              max={12}
              step={0.05}
              label="$\ell$"
              onChange={(v) => set({ spike: v })}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 320} narrowAspect={350 / 300} build={buildRanks} />
      </div>
    </FigureFrame>
  )
}
