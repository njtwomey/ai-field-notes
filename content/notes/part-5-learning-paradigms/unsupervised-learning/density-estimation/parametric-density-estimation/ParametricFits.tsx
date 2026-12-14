import { useCallback, useMemo } from 'react'
import { cartesian, histogram as bars, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, useHeldRange } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { gamma } from 'omai-engine/dists'
import { keyFromPath } from 'omai-engine/random'
import { histogram, type FitFamily } from 'omai-engine/stats'
import { linspace, toFlat } from 'omai-engine/tensor'
import { fitFamilies, heldOutScore } from '../_shared/parametric'

const TRUTH = gamma(2, 1)
const X_LIMITS: [number, number] = [0, 10]
const GRID = Array.from(toFlat(linspace(0.001, X_LIMITS[1], 300)))
const TRUE_DENSITY = Array.from(toFlat(TRUTH.prob(GRID)))
const FAMILIES: FitFamily[] = ['normal', 'gamma', 'logNormal']
const NAMES: Partial<Record<FitFamily, string>> = { normal: 'normal', gamma: 'gamma', logNormal: 'log-normal' }
const N_TEST = 2000

/** Each family's palette slot, fixed across the two panels. */
const colourOf = (t: Tokens, family: FitFamily) => (family === 'normal' ? t.tab0 : family === 'gamma' ? t.tab1 : t.tab2)

/**
 * A gamma sample fitted by maximum likelihood with a normal, a gamma and a log-normal family: the fitted densities
 * over a histogram, the quantile–quantile points of each fit, and each fit's mean log density on a held-out sample.
 */
export function ParametricFits() {
  const t = useTokens()
  const { values, set } = useParams({ n: 100, seed: 3 })
  const { n, seed } = values
  const study = useMemo(() => {
    const train = Array.from(toFlat(TRUTH.sample(keyFromPath(0, seed, 0), [n])))
    const test = Array.from(toFlat(TRUTH.sample(keyFromPath(0, seed, 1), [N_TEST])))
    const hist = histogram(train, { bins: 'fd', density: true })
    const edges = Array.from(toFlat(hist.edges))
    return {
      fits: fitFamilies(train, test, FAMILIES, GRID),
      truthScore: heldOutScore(TRUTH, test),
      edges,
      heights: Array.from(toFlat(hist.counts)),
      centres: edges.slice(0, -1).map((e, i) => (e + edges[i + 1]) / 2),
    }
  }, [n, seed])

  const densityRange = useHeldRange(fitRange([0, ...TRUE_DENSITY, ...study.heights]), String(n))
  const qqRange = fitRange(study.fits.flatMap((f) => [...f.qq.theoretical, ...f.qq.empirical]))

  const buildDensity = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(study.centres, {
            bins: study.edges,
            weights: study.heights,
            name: 'sample',
            colour: t.muted,
            opacity: 0.35,
          }),
          lines([
            { name: 'true gamma(2, 1)', x: GRID, y: TRUE_DENSITY, colour: t.fg, width: 1.5, dash: 'dashed' },
            ...study.fits.map((f) => ({
              name: `${NAMES[f.family]} fit`,
              x: GRID,
              y: f.density,
              colour: colourOf(t, f.family),
              width: 2,
            })),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'x', limits: X_LIMITS },
          y: { label: 'density', limits: [0, densityRange[1]] },
        },
      ),
    [study, densityRange, t],
  )

  const buildQq = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'perfect fit', x: qqRange, y: qqRange, colour: t.muted, width: 1, dash: 'dashed' }]),
          points(
            study.fits.map((f) => ({
              name: NAMES[f.family],
              x: f.qq.theoretical,
              y: f.qq.empirical,
              colour: colourOf(t, f.family),
              size: 4,
              opacity: 0.7,
            })),
          ),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'fitted quantile', limits: qqRange },
          y: { label: 'sample quantile', limits: qqRange },
        },
      ),
    [study, qqRange, t],
  )

  const score = (f: (typeof study.fits)[number]) => `${formatNumber(f.heldOut)} (AIC ${formatNumber(f.aic)})`

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Three families fitted to one skewed sample"
      caption="Left: a sample from a gamma distribution with shape 2 and rate 1 (grey histogram, true density ink and dashed), fitted by maximum likelihood with a normal, a gamma and a log-normal family. Right: each fit's quantile–quantile plot, the sorted sample against the fitted quantiles at levels $(i - \tfrac{1}{2})/n$; a correct family puts the points on the diagonal. The normal fit's points curve above the diagonal at both ends: the sample has no negative values and a longer right tail than the fit. The log-normal fit's points fall below the diagonal far to the right, where its tail is heavier than the gamma's. The readouts are the mean log density of 2000 held-out points under each fit, in nats per point (higher is better), with the AIC on the fitting sample. At seed 3, the AICs of the gamma and log-normal fits differ by 1.5 with 20 points and by 121 with 1000."
      controls={
        <>
          <NumberField
            label="sample size $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={10}
            max={2000}
            step={10}
            integer
            ladder={[20, 100, 1000]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        ...study.fits.map((f) => ({ label: `held-out score, ${NAMES[f.family]}`, value: score(f) })),
        { label: 'held-out score, true density', value: formatNumber(study.truthScore) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 300} build={buildDensity} />
        <ResponsiveChart className="min-w-0" square build={buildQq} />
      </div>
    </FigureFrame>
  )
}
