import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import {
  axesOf,
  type BandwidthClass,
  fromAxes,
  kdeWithMatrix,
  type Matrix2,
  referenceBandwidth,
  type Target,
  targetSamples,
  WINDOWS,
} from '../_shared/bandwidth-matrix'

type Mode = BandwidthClass | 'drawn'

const CELLS = 48
const N_TEST = 1000
/** The handles sit on the kernel's two-standard-deviation ellipse. */
const REACH = 2
const TARGETS = [
  { value: 'correlated', label: 'correlated Gaussian' },
  { value: 'banana', label: 'banana' },
] as const satisfies readonly { value: Target; label: string }[]
const MODES = [
  { value: 'scalar', label: 'scalar $h^2 I$' },
  { value: 'diagonal', label: 'diagonal' },
  { value: 'full', label: 'full' },
  { value: 'drawn', label: 'drawn' },
] as const satisfies readonly { value: Mode; label: string }[]

const mean = (xs: readonly number[]) => xs.reduce((a, b) => a + b, 0) / xs.length

/**
 * A two-dimensional Gaussian kernel density estimate under a scalar, diagonal, full or hand-drawn bandwidth matrix H.
 * The ellipse is the kernel's two-standard-deviation contour, centred on the sample mean; its two handles are conjugate
 * semi-axes u₁, u₂ with H = u₁u₁ᵀ + u₂u₂ᵀ.
 */
export function BandwidthMatrices() {
  const t = useTokens()
  const { values, set } = useParams({
    target: 'correlated' as Target,
    mode: 'scalar' as Mode,
    n: 300,
    seed: 5,
    u1x: 0.3,
    u1y: 0.3,
    u2x: 0.2,
    u2y: -0.2,
  })
  const { target, mode, n, seed } = values
  const box = WINDOWS[target]
  const samples = useMemo(() => targetSamples(target, n, N_TEST, seed), [target, n, seed])
  const centre = useMemo(
    () => [mean(samples.train.map((r) => r[0])), mean(samples.train.map((r) => r[1]))] as [number, number],
    [samples],
  )
  const H: Matrix2 = useMemo(
    () =>
      mode === 'drawn'
        ? fromAxes([values.u1x, values.u1y], [values.u2x, values.u2y])
        : referenceBandwidth(samples.train, mode),
    [mode, samples, values.u1x, values.u1y, values.u2x, values.u2y],
  )
  const axes = useMemo(
    () =>
      mode === 'drawn'
        ? ([
            [values.u1x, values.u1y],
            [values.u2x, values.u2y],
          ] as const)
        : axesOf(H),
    [mode, H, values.u1x, values.u1y, values.u2x, values.u2y],
  )
  const gx = useMemo(() => Array.from(toFlat(linspace(box.x[0], box.x[1], CELLS))), [box])
  const gy = useMemo(() => Array.from(toFlat(linspace(box.y[0], box.y[1], CELLS))), [box])
  const field = useMemo(() => {
    const flat = kdeWithMatrix(
      samples.train,
      H,
      gy.flatMap((y) => gx.map((x) => [x, y])),
    )
    return gy.map((_, r) => flat.slice(r * CELLS, (r + 1) * CELLS))
  }, [samples, H, gx, gy])
  const score = useMemo(
    () => ({
      estimate: mean(kdeWithMatrix(samples.train, H, samples.test).map(Math.log)),
      truth: mean(samples.logTrue),
    }),
    [samples, H],
  )

  const handles = axes.map((u): [number, number] => [centre[0] + REACH * u[0], centre[1] + REACH * u[1]])

  const build = useCallback(
    (fig: Figure) => {
      const theta = Array.from({ length: 73 }, (_, i) => (2 * Math.PI * i) / 72)
      const [u1, u2] = axes
      const ellipse = {
        x: theta.map((s) => centre[0] + REACH * (u1[0] * Math.cos(s) + u2[0] * Math.sin(s))),
        y: theta.map((s) => centre[1] + REACH * (u1[1] * Math.cos(s) + u2[1] * Math.sin(s))),
      }
      const top = Math.max(...field.flat())
      return cartesian(
        [
          heatmap(field, { x: gx, y: gy, ramp: palette.sequential, range: [0, top], label: 'estimate', opacity: 0.85 }),
          points([
            {
              name: 'sample',
              x: samples.train.map((r) => r[0]),
              y: samples.train.map((r) => r[1]),
              colour: t.fg,
              size: 3,
              opacity: 0.5,
            },
          ]),
          lines([
            { name: 'kernel ellipse', ...ellipse, colour: t.fg, width: 2 },
            {
              name: 'semi-axes',
              x: [handles[0][0], centre[0], handles[1][0]],
              y: [handles[0][1], centre[1], handles[1][1]],
              colour: t.fg,
              width: 1,
              dash: 'dashed',
            },
          ]),
        ],
        { figure: fig, aspect: 'equal', x: { label: '$x_1$', limits: box.x }, y: { label: '$x_2$', limits: box.y } },
      )
    },
    [axes, centre, field, gx, gy, handles, samples, t, box],
  )

  const correlation = H[0][1] / Math.sqrt(H[0][0] * H[1][1])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Scalar, diagonal and full bandwidth matrices"
      caption="A Gaussian kernel density estimate (shading) of a sample (dots) under four bandwidth matrices. The scalar class uses one width in every direction, the diagonal class one width per axis, and the full class the sample covariance scaled by Scott's factor $n^{-1/6}$, so its kernels lean with the data. The ellipse is the kernel's two-standard-deviation contour; drag either handle to draw your own $H$, which switches the class to drawn. The readout compares the estimate's mean log density on 1000 held-out points with the true density's. On the correlated Gaussian the full matrix scores best of the three rules; on the banana no single ellipse follows the curve, so at the defaults (300 points, seed 5) all three score within 0.02 of each other."
      controls={
        <>
          <Choice label="target" value={target} options={TARGETS} onChange={(v) => set({ target: v })} />
          <Choice label="bandwidth matrix" value={mode} options={MODES} onChange={(v) => set({ mode: v })} />
          <NumberField
            label="sample size $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={1000}
            step={10}
            integer
            ladder={[50, 300, 1000]}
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
        { label: '$H_{11}$, $H_{22}$', value: `${formatNumber(H[0][0])}, ${formatNumber(H[1][1])}` },
        { label: 'correlation of the kernel', value: formatNumber(correlation) },
        { label: 'held-out log density, estimate', value: formatNumber(score.estimate) },
        { label: 'held-out log density, truth', value: formatNumber(score.truth) },
      ]}
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={handles}
              constrain={inBox(box.x, box.y)}
              onChange={(pts) => {
                const [p, q] = pts
                if (!p || !q) return
                set({
                  mode: 'drawn',
                  u1x: (p[0] - centre[0]) / REACH,
                  u1y: (p[1] - centre[1]) / REACH,
                  u2x: (q[0] - centre[0]) / REACH,
                  u2y: (q[1] - centre[1]) / REACH,
                })
              }}
              colour={t.tab0}
              labels={['first semi-axis', 'second semi-axis']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
