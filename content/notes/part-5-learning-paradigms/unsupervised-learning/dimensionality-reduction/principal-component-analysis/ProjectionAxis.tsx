import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, segments, type Segment, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  NumberField,
  onCircle,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { Generator } from 'omai-engine/random'
import { eigh } from 'omai-engine/numerics/linalg'
import { cov } from 'omai-engine/stats'
import { linspace, mean, toArray, toFlat } from 'omai-engine/tensor'

const N = 100
const ARROW = 3

/** Centred points from a correlated Gaussian: x₂ = 0.6 x₁ + noise. */
function sample(): [number, number][] {
  const e = toArray(new Generator(5).normal([N, 2])) as number[][]
  const raw = e.map(([e1, e2]) => {
    const a = 1.6 * e1
    return [a, 0.6 * a + 0.6 * e2] as [number, number]
  })
  const [mx, my] = toFlat(mean(raw, 0))
  return raw.map(([x, y]) => [x - mx, y - my])
}

/** Fold an angle in degrees into [−90, 90): u and −u span the same line. */
const fold = (deg: number) => ((((deg + 90) % 180) + 180) % 180) - 90
const rad = (deg: number) => (deg * Math.PI) / 180

const onTip = onCircle([0, 0], ARROW)

export function ProjectionAxis() {
  const { values: state, set } = useParams({ angle: -30 })
  const { angle } = state
  const tk = useTokens()
  const data = useMemo(() => {
    const pts = sample()
    const covariance = cov(pts, undefined, { rowvar: false, ddof: 0 })
    const [[sxx, sxy], [, syy]] = toArray(covariance) as number[][]
    // omai's eigh is ascending with the eigenvectors as columns: the last column is the first principal direction.
    const { eigenvalues, eigenvectors } = eigh(covariance)
    const [small, large] = toFlat(eigenvalues)
    const e = toArray(eigenvectors) as number[][]
    const eig = { values: [large, small] }
    const v = [e[0][1], e[1][1]]
    // Projected variance u'Su along every direction, for the curve in the right panel.
    const thetas = toFlat(linspace(-90, 90, 181))
    const variance = thetas.map((t) => {
      const [c, s] = [Math.cos(rad(t)), Math.sin(rad(t))]
      return c * c * sxx + 2 * c * s * sxy + s * s * syy
    })
    const total = sxx + syy
    const error = variance.map((v) => total - v)
    return {
      pts,
      total,
      thetas,
      variance,
      error,
      top: fitRange([0, ...variance, ...error])[1],
      eig,
      pc1: fold((Math.atan2(v[1], v[0]) * 180) / Math.PI),
    }
  }, [])

  const fit = useMemo(() => {
    const u: [number, number] = [Math.cos(rad(angle)), Math.sin(rad(angle))]
    const proj = data.pts.map(([x, y]) => {
      const z = u[0] * x + u[1] * y
      return [u[0] * z, u[1] * z] as [number, number]
    })
    const variance = data.pts.reduce((s, [x, y]) => s + (u[0] * x + u[1] * y) ** 2, 0) / N
    const residuals: Segment[] = data.pts.map((p, i) => ({ from: p, to: proj[i] }))
    const tip: [number, number] = [ARROW * u[0], ARROW * u[1]]
    return { u, tip, proj, variance, error: data.total - variance, residuals }
  }, [angle, data])

  const { tip } = fit
  const buildPoints = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'axis',
              x: [-8 * fit.u[0], 8 * fit.u[0]],
              y: [-8 * fit.u[1], 8 * fit.u[1]],
              colour: tk.muted,
              width: 1,
            },
          ]),
          points([
            { name: 'data', x: data.pts.map((p) => p[0]), y: data.pts.map((p) => p[1]), colour: tk.tab0 },
            { name: 'projection', x: fit.proj.map((p) => p[0]), y: fit.proj.map((p) => p[1]), colour: tk.tab1 },
          ]),
          segments(fit.residuals, { colour: tk.muted, width: 1 }),
          vectorField([{ from: [0, 0], to: fit.tip, magnitude: 1 }], { colour: tk.fg, head: 10, width: 2 }),
          points([
            {
              x: [fit.tip[0]],
              y: [fit.tip[1]],
              labels: ['u'],
              symbol: 'none',
              labelOffset: [6, -12],
              labelColour: tk.fg,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-5, 5] },
          y: { label: '$x_2$', limits: [-4, 4] },
        },
      ),
    [data, fit, tk],
  )
  const buildCurves = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'projected variance', x: data.thetas, y: data.variance, colour: tk.tab1, width: 2 },
            { name: 'reconstruction MSE', x: data.thetas, y: data.error, colour: tk.tab2, width: 2 },
          ]),
          points([
            {
              name: 'current $u$',
              x: [angle, angle],
              y: [fit.variance, fit.error],
              colour: tk.fg,
              symbol: 'diamond',
              size: 16,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'direction of $u$ (degrees)', limits: [-90, 90] },
          y: { label: 'per point', limits: [0, data.top] },
        },
      ),
    [data, fit, angle, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Maximum variance is minimum reconstruction error"
      controls={
        <NumberField
          label="direction of $u$ (degrees)"
          value={angle}
          onChange={(v) => set({ angle: v })}
          min={-90}
          max={90}
          step={1}
          format={(v) => `${v}°`}
        />
      }
      caption="Left: each point (blue) is projected (orange) onto the line through the origin in direction $u$; the grey segments are the reconstruction errors. Drag the tip of the arrow $u$, or the vertical line on the right, or use the slider. Right: the variance of the projections (orange) and the mean squared reconstruction error (green) for every direction, with the current direction as ink diamonds. They always sum to the total variance, so the direction that maximises one minimises the other: the first principal component."
      readouts={[
        { label: 'projected variance uᵀSu', value: formatNumber(fit.variance) },
        { label: 'reconstruction MSE', value: formatNumber(fit.error) },
        { label: 'sum (total variance)', value: formatNumber(data.total) },
        {
          label: 'first principal component',
          value: `${formatNumber(data.pc1)}°, λ₁ = ${formatNumber(data.eig.values[0])}`,
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildPoints}
          overlay={
            <DraggablePoints
              points={[tip]}
              constrain={onTip}
              colour={tk.tab3}
              labels={['u']}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ angle: Math.round(fold((Math.atan2(p[1], p[0]) * 180) / Math.PI)) })
              }}
            />
          }
        />
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 320}
          narrowAspect={350 / 320}
          build={buildCurves}
          overlay={
            <DraggableLine
              colour={tk.tab3}
              axis="x"
              value={angle}
              onChange={(v) => set({ angle: v })}
              min={-90}
              max={90}
              step={1}
              label="direction"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
