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
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { chi2 } from 'omai-engine/dists'
import { item } from 'omai-engine/tensor'
import { classicalAndRobust, correlationOf, ellipse, gaussianRows, type Matrix } from '../_shared/statistical-outliers'

const N_CLEAN = 170
/** The clean data's covariance: unit variances, correlation 0.8. */
const SIGMA: Matrix = [
  [1, 0.8],
  [0.8, 1],
]
const SPREAD = 0.2
const LIMITS: [number, number] = [-4.5, 4.5]
/** The 97.5% quantile of χ² with 2 degrees of freedom, the flagging threshold on d². */
const R2 = item(chi2(2).ppf(0.975))
const FITS = [
  { value: 'mcd', label: 'minimum covariance determinant' },
  { value: 'classical', label: 'classical mean and covariance' },
] as const
type FitKey = (typeof FITS)[number]['value']

/**
 * The masking example: a correlated Gaussian cloud and a planted cluster across its short axis. Classical and minimum
 * covariance determinant (omai FastMCD) fits, each as its 97.5% ellipse, and the points flagged by d² > χ²₂,₀.₉₇₅.
 */
export function MaskedCluster() {
  const t = useTokens()
  const { values, set } = useParams({ planted: 30, cx: 2, cy: -2, seed: 7, flagWith: 'mcd' as FitKey })
  const { planted, cx, cy, seed, flagWith } = values

  const base = useMemo(
    () => ({
      clean: gaussianRows(seed, N_CLEAN, SIGMA),
      noise: gaussianRows(seed + 1000, 90, [
        [1, 0],
        [0, 1],
      ]),
    }),
    [seed],
  )
  const x = useMemo(
    () => [...base.clean, ...base.noise.slice(0, planted).map((r) => [cx + SPREAD * r[0], cy + SPREAD * r[1]])],
    [base, planted, cx, cy],
  )
  const fits = useMemo(() => classicalAndRobust(x), [x])
  const count = (d2: number[]) => ({
    planted: d2.slice(N_CLEAN).filter((v) => v > R2).length,
    clean: d2.slice(0, N_CLEAN).filter((v) => v > R2).length,
  })
  const flags = { classical: count(fits.classical.d2), mcd: count(fits.mcd.d2) }

  const build = useCallback(
    (fig: Figure) => {
      const d2 = fits[flagWith].d2
      const flagged = x.filter((_, i) => d2[i] > R2)
      const bad = x.slice(N_CLEAN)
      return cartesian(
        [
          points(
            [
              {
                name: `flagged by the ${flagWith === 'mcd' ? 'MCD' : 'classical'} fit`,
                x: flagged.map((r) => r[0]),
                y: flagged.map((r) => r[1]),
                colour: t.fg,
                size: 11,
                symbol: 'diamond',
              },
              {
                name: 'clean',
                x: base.clean.map((r) => r[0]),
                y: base.clean.map((r) => r[1]),
                colour: t.muted,
                size: 5,
              },
              { name: 'planted', x: bad.map((r) => r[0]), y: bad.map((r) => r[1]), colour: t.tab3, size: 5 },
            ].filter((s) => s.x.length > 0),
          ),
          lines([
            { name: 'true 97.5% ellipse', ...ellipse([0, 0], SIGMA, R2), colour: t.fg, width: 1.5, dash: 'dashed' },
            {
              name: 'classical',
              ...ellipse(fits.classical.location, fits.classical.covariance, R2),
              colour: t.tab1,
              width: 2,
            },
            {
              name: 'minimum covariance determinant',
              ...ellipse(fits.mcd.location, fits.mcd.covariance, R2),
              colour: t.tab0,
              width: 2.5,
            },
          ]),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁', limits: LIMITS }, y: { label: 'x₂', limits: LIMITS } },
      )
    },
    [x, base, fits, flagWith, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A cluster across the short axis hides from the classical fit"
      caption={`${N_CLEAN} points from a Gaussian with unit variances and correlation 0.8 (grey) and ${planted} planted points in a tight cluster (amber). Each curve is a 97.5% ellipse, the points with squared Mahalanobis distance below ${formatNumber(R2)} under a fit. Ink dashed: the true ellipse of the clean data. Orange: the classical mean and covariance of all points, which the cluster pulls toward itself and rounds off. Blue: the minimum covariance determinant, which fits the clean core. Ink diamonds mark the points the chosen fit flags. Drag the cluster's centre: inside the dashed ellipse, along the long axis, neither fit flags it.`}
      controls={
        <>
          <Select label="flag with" value={flagWith} options={FITS} onChange={(v) => set({ flagWith: v })} />
          <NumberField
            label="planted points"
            value={planted}
            onChange={(v) => set({ planted: v })}
            min={0}
            max={90}
            step={1}
            integer
            ladder={[10, 30, 60]}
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
        {
          label: 'correlation: true, classical, MCD',
          value: `0.8, ${formatNumber(correlationOf(fits.classical.covariance))}, ${formatNumber(correlationOf(fits.mcd.covariance))}`,
        },
        {
          label: 'classical fit flags: planted, clean',
          value: `${flags.classical.planted} of ${planted}, ${flags.classical.clean} of ${N_CLEAN}`,
        },
        {
          label: 'MCD fit flags: planted, clean',
          value: `${flags.mcd.planted} of ${planted}, ${flags.mcd.clean} of ${N_CLEAN}`,
        },
        { label: 'clean points expected above the threshold', value: formatNumber(0.025 * N_CLEAN) },
      ]}
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[[cx, cy]]}
              onChange={([p]) => p && set({ cx: p[0], cy: p[1] })}
              constrain={inBox([-4, 4], [-4, 4])}
              colour={t.tab3}
              labels={['centre of the planted cluster']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
