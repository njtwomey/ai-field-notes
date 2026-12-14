import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { zeroRange } from '../../_shared/figure-helpers'
import { kalmanFilter, type LinearGaussianModel, rtsSmoother } from 'omai-engine/dynamics/filtering'
import { covarianceEllipse } from 'omai-engine/numerics/geometry'
import { toFlat } from 'omai-engine/tensor'
import { constantVelocity, positionRmse, simulate, type Vec } from '../_shared/linear-gaussian'

const STEPS = 40
const Q = 0.01
const M0 = [0, 0, 0, 0]
const P0 = [
  [1, 0, 0, 0],
  [0, 1, 0, 0],
  [0, 0, 1, 0],
  [0, 0, 0, 1],
]

type Show = 'both' | 'filter' | 'smoother'
const SHOW: { value: Show; label: string }[] = [
  { value: 'both', label: 'both' },
  { value: 'filter', label: 'filter' },
  { value: 'smoother', label: 'smoother' },
]

/** One estimate per step: the state mean and the 2 × 2 position covariance. */
type Estimate = { m: Vec; P: [[number, number], [number, number]] }

/** Stacked [T, 4] means and [T, 4, 4] covariances as per-step estimates. */
function estimates(means: ArrayLike<number>, covs: ArrayLike<number>): Estimate[] {
  return Array.from({ length: STEPS }, (_, t) => ({
    m: Array.from({ length: 4 }, (_, i) => means[4 * t + i]),
    P: [
      [covs[16 * t], covs[16 * t + 1]],
      [covs[16 * t + 4], covs[16 * t + 5]],
    ],
  }))
}

/** The 2σ contour of a position estimate, closed by repeating its first point. */
function contour(e: Estimate) {
  const p = toFlat(covarianceEllipse([e.m[0], e.m[1]], e.P, { nStd: 2, points: 48 }).points)
  const x = p.filter((_, i) => i % 2 === 0)
  const y = p.filter((_, i) => i % 2 === 1)
  return { x: [...x, x[0]], y: [...y, y[0]] }
}

export function SmootherTracking() {
  const t = useTokens()
  const { values, set } = useParams({ logR: 0, seed: 7, show: 'both' as Show })

  const r = useMemo(() => {
    const cv = constantVelocity(Q, 10 ** values.logR, 'round')
    const world = simulate(cv, STEPS, values.seed)
    const model: LinearGaussianModel = { F: cv.A, H: cv.C, Q: cv.Q, R: cv.R, x0: M0, P0 }
    const filter = kalmanFilter(model, world.x)
    const smoother = rtsSmoother(model, filter)
    const filtered = estimates(toFlat(filter.means), toFlat(filter.covariances))
    const smoothed = estimates(toFlat(smoother.means), toFlat(smoother.covariances))
    const px = world.z.map((s) => s[0])
    const py = world.z.map((s) => s[1])
    // Rounded to multiples of 5 so the axis ends fall on tick marks.
    const cx = 5 * Math.round((Math.min(...px) + Math.max(...px)) / 10)
    const cy = 5 * Math.round((Math.min(...py) + Math.max(...py)) / 10)
    const half =
      5 * Math.ceil((Math.max(Math.max(...px) - Math.min(...px), Math.max(...py) - Math.min(...py)) / 2 + 5) / 5)
    return {
      ...world,
      filtered,
      smoothed,
      cx,
      cy,
      half,
      rmse: {
        measurements: positionRmse(world.x, world.z),
        filter: positionRmse(
          filtered.map((s) => s.m),
          world.z,
        ),
        smoother: positionRmse(
          smoothed.map((s) => s.m),
          world.z,
        ),
      },
    }
  }, [values.logR, values.seed])

  const buildPlane = useCallback(
    (fig: Figure) => {
      // The track and its 2σ contours every fifth step, in one colour per estimator.
      const path = (name: string, est: Estimate[], colour: string) => [
        { name, x: est.map((s) => s.m[0]), y: est.map((s) => s.m[1]), colour },
        ...est
          .filter((_, i) => i % 5 === 2)
          .map((s) => ({ name, ...contour(s), colour, dash: 'dashed' as const, width: 1.5 })),
      ]
      return cartesian(
        [
          lines([
            { name: 'true path', x: r.z.map((s) => s[0]), y: r.z.map((s) => s[1]), colour: t.fg },
            ...(values.show !== 'smoother' ? path('filter', r.filtered, t.tab0) : []),
            ...(values.show !== 'filter' ? path('smoother', r.smoothed, t.tab1) : []),
          ]),
          points([{ name: 'measurements', x: r.x.map((v) => v[0]), y: r.x.map((v) => v[1]), colour: t.tab2, size: 6 }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x$', limits: [r.cx - r.half, r.cx + r.half] },
          y: { label: '$y$', limits: [r.cy - r.half, r.cy + r.half] },
        },
      )
    },
    [r, values.show, t],
  )

  const time = r.z.map((_, i) => i + 1)
  const spread = useMemo(
    () => ({
      filter: r.filtered.map((s) => Math.sqrt(s.P[0][0])),
      smoother: r.smoothed.map((s) => Math.sqrt(s.P[0][0])),
    }),
    [r],
  )
  const tRange = useHeldRange([1, STEPS])
  const sdRange = useHeldRange(zeroRange([...spread.filter, ...spread.smoother]))
  const buildSpread = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'filter', x: time, y: spread.filter, colour: t.tab0 },
            { name: 'smoother', x: time, y: spread.smoother, colour: t.tab1 },
          ]),
        ],
        { figure: fig, x: { label: 'step $t$', limits: tRange }, y: { label: 'sd of $x$-position', limits: sdRange } },
      ),
    [time, spread, t, tRange, sdRange],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Filtering and smoothing the same track"
      controls={
        <>
          <NumberField
            label="measurement noise $r$"
            value={10 ** values.logR}
            onChange={(v) => set({ logR: Math.round(Math.log10(v) * 10) / 10 })}
            min={0.1}
            max={10}
            log
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={20}
            step={1}
            integer
          />
          <Choice label="show" value={values.show} options={SHOW} onChange={(v) => set({ show: v })} />
        </>
      }
      readouts={[
        { label: 'RMSE, raw measurements', value: formatNumber(r.rmse.measurements) },
        { label: 'RMSE, filter', value: formatNumber(r.rmse.filter) },
        { label: 'RMSE, smoother', value: formatNumber(r.rmse.smoother) },
      ]}
      caption="The same constant-velocity track as in the Kalman filter note, with the filter's noise settings equal to the true ones. The filter estimates each position from the measurements up to that time. The smoother uses all of them. Dashed contours are $2\sigma$ regions every fifth step. The lower chart gives the posterior standard deviation of the $x$-position: the smoother's is smaller everywhere except at the last step, where the two coincide, and it is largest near the ends, which have data on one side only."
    >
      <div className="space-y-4">
        <div className="mx-auto w-full max-w-xl">
          <ResponsiveChart square build={buildPlane} />
        </div>
        <ResponsiveChart aspect={720 / 180} narrowAspect={2.2} build={buildSpread} />
      </div>
    </FigureFrame>
  )
}
