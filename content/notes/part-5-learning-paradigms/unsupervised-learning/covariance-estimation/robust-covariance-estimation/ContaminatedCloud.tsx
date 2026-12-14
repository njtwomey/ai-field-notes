import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { covarianceEstimator, minCovDet, tylerScatter } from 'omai-engine/covariance'
import { chi2 } from 'omai-engine/dists'
import { item, toArray, toFlat } from 'omai-engine/tensor'
import { ellipse, gaussianRows, majorAxisAngle, standardNormalRows, type Matrix } from '../_shared/covariance'

const N = 120
/** The clean data's covariance: variances 2 and 1, correlation 0.85, major axis at 33.7°. */
const SIGMA: Matrix = [
  [2, 1.2],
  [1.2, 1],
]
const SPREAD = 0.3
const X_RANGE: [number, number] = [-6, 6]
const Y_RANGE: [number, number] = [-5, 5]
/** The 97.5% quantile of χ² with 2 degrees of freedom: the squared radius of each ellipse. */
const R2 = item(chi2(2).ppf(0.975))

const correlation = (c: Matrix) => c[0][1] / Math.sqrt(c[0][0] * c[1][1])

/**
 * A Gaussian cloud with a planted cluster of outliers: the classical covariance, the minimum covariance determinant
 * (omai's FastMCD, reweighted) and Tyler's M-estimator about the coordinate-wise median, each as its 97.5% ellipse.
 */
export function ContaminatedCloud() {
  const t = useTokens()
  const { values, set } = useParams({ fraction: 0.2, cx: 2, cy: -2.5, seed: 1 })
  const { fraction, cx, cy, seed } = values
  const planted = Math.round(fraction * N)

  const base = useMemo(
    () => ({ core: gaussianRows(seed, N, SIGMA), noise: standardNormalRows(seed + 1, N, 2) }),
    [seed],
  )
  const x = useMemo(
    () =>
      base.core.map((row, i) =>
        i >= N - planted ? [cx + SPREAD * base.noise[i][0], cy + SPREAD * base.noise[i][1]] : row,
      ),
    [base, planted, cx, cy],
  )
  const fits = useMemo(() => {
    const classical = covarianceEstimator({ method: 'empirical' }).fit({ x }).params
    const mcd = minCovDet({}).fit({ x }).params
    const fit = tylerScatter(x, { location: 'median' })
    const tyler = { location: Array.from(toFlat(fit.location)), covariance: toArray(fit.scatter) as Matrix }
    return { classical, mcd, tyler }
  }, [x])
  const flagged = fits.mcd.support.flatMap((inlier, i) => (inlier ? [] : [i]))
  const caught = flagged.filter((i) => i >= N - planted).length

  const build = useCallback(
    (fig: Figure) => {
      const clean = x.slice(0, N - planted)
      const bad = x.slice(N - planted)
      const truth = ellipse([0, 0], SIGMA, R2)
      const classical = ellipse(fits.classical.location, fits.classical.covariance, R2)
      const mcd = ellipse(fits.mcd.location, fits.mcd.covariance, R2)
      const tyler = ellipse(fits.tyler.location, fits.tyler.covariance, R2)
      return cartesian(
        [
          points(
            [
              { name: 'clean', x: clean.map((r) => r[0]), y: clean.map((r) => r[1]), colour: t.muted, size: 6 },
              { name: 'planted', x: bad.map((r) => r[0]), y: bad.map((r) => r[1]), colour: t.tab7, size: 6 },
            ].filter((s) => s.x.length > 0),
          ),
          lines([
            { name: 'true 97.5% ellipse', ...truth, colour: t.fg, width: 1.5, dash: 'dashed' },
            { name: 'classical', ...classical, colour: t.tab1, width: 2 },
            { name: 'minimum covariance determinant', ...mcd, colour: t.tab0, width: 2.5 },
            { name: "Tyler's M-estimator", ...tyler, colour: t.tab2, width: 2 },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: X_RANGE },
          y: { label: '$x_2$', limits: Y_RANGE },
        },
      )
    },
    [x, planted, fits, t],
  )

  const angle = (c: Matrix) => `${formatNumber(majorAxisAngle(c))}°`
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Outliers rotate the classical ellipse, not the robust one"
      caption={`${N} points: a Gaussian cloud with correlation 0.85 (grey), of which a fraction $\\varepsilon$ is replaced by a tight cluster (red). Each curve is a 97.5% ellipse, the points within squared Mahalanobis distance 7.38 of the estimated centre. Dashed ink: the clean data's true ellipse. Orange: the classical mean and covariance, which stretch toward the cluster. Blue: the minimum covariance determinant (FastMCD with reweighting), which fits the clean core. Green: Tyler's M-estimator about the coordinate-wise median, which downweights far points but has a lower breakdown point. Drag the cluster's centre; raise $\\varepsilon$ and watch each estimator break.`}
      controls={
        <>
          <NumberField
            label="contamination $\varepsilon$"
            value={fraction}
            onChange={(v) => set({ fraction: v })}
            min={0}
            max={0.45}
            step={0.01}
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
        { label: 'planted points', value: `${planted} of ${N}` },
        {
          label: 'major axis: true, classical, MCD, Tyler',
          value: `${angle(SIGMA)}, ${angle(fits.classical.covariance)}, ${angle(fits.mcd.covariance)}, ${angle(fits.tyler.covariance)}`,
        },
        {
          label: 'correlation: true, classical, MCD, Tyler',
          value: [SIGMA, fits.classical.covariance, fits.mcd.covariance, fits.tyler.covariance]
            .map((c) => formatNumber(correlation(c)))
            .join(', '),
        },
        { label: 'MCD outliers: planted, clean', value: `${caught}, ${flagged.length - caught}` },
      ]}
    >
      <div className="mx-auto w-full max-w-2xl">
        <ResponsiveChart
          aspect={12 / 10}
          build={build}
          overlay={
            <DraggablePoints
              points={[[cx, cy]]}
              onChange={([p]) => p && set({ cx: p[0], cy: p[1] })}
              constrain={inBox([-5, 5], [-4.5, 4.5])}
              colour={t.tab7}
              labels={['centre of the planted cluster']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
