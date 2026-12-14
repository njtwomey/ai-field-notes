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
import { EXAMPLE_COVARIANCE, gaussianRows, planeSplit } from '../_shared/pca-monitoring'

const N = 200
const LIMITS: [number, number] = [-5.5, 5.5]

/**
 * The worked example in the plane: normal data with λ₁ = 4 along (1, 1)/√2 and λ₂ = 0.25 across it, PCA with one
 * component, and a draggable test point split into its projection (T²) and its residual (Q). The rectangle is where
 * both statistics pass; the dashed ellipse is where d² passes at the same false-alarm rate.
 */
export function SubspaceSplit() {
  const t = useTokens()
  const { values, set } = useParams({ px: 1, py: -1, alpha: 0.01, seed: 1 })
  const { px, py, alpha, seed } = values

  const x = useMemo(() => gaussianRows(seed, 1, N, EXAMPLE_COVARIANCE), [seed])
  const split = useMemo(() => planeSplit(x, alpha), [x, alpha])
  const at = split.at([px, py])
  const flags = [at.T2 > split.t2Limit ? 'T²' : null, at.Q > split.qLimit ? 'Q' : null].filter((s) => s !== null)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'first principal axis', ...split.axis, colour: t.muted, width: 1 },
            { name: '$T^2$ and $Q$ both pass', ...split.box, colour: t.fg, width: 2 },
            { name: '$d^2$ passes', ...split.ellipse, colour: t.fg, width: 1.5, dash: 'dashed' },
            {
              name: 'score along $v_1$ ($T^2$)',
              x: [split.mean[0], at.hat[0]],
              y: [split.mean[1], at.hat[1]],
              colour: t.tab0,
              width: 3,
            },
            { name: 'residual ($Q$)', x: [at.hat[0], px], y: [at.hat[1], py], colour: t.tab1, width: 3 },
          ]),
          points([
            { name: 'normal data', x: x.map((r) => r[0]), y: x.map((r) => r[1]), colour: t.muted, size: 5 },
            { name: 'reconstruction $\\hat{x}$', x: [at.hat[0]], y: [at.hat[1]], colour: t.tab0, size: 9 },
          ]),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁', limits: LIMITS }, y: { label: 'x₂', limits: LIMITS } },
      ),
    [x, split, at, px, py, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One point, two statistics"
      caption={`${N} normal points (grey) from a Gaussian with variance 4 along the diagonal and 0.25 across it. PCA keeps the first component (grey axis). Drag the test point: its score along the axis (blue) gives $T^2$, and its residual to the reconstruction $\\hat{x}$ (orange) gives $Q$. The solid ink rectangle is where both pass at false-alarm rate $\\alpha$, with the F limit on $T^2$ and Box's limit on $Q$; the ink dashed ellipse is where the squared Mahalanobis distance $d^2$ passes the $\\chi^2_2$ limit at the same $\\alpha$. A point just across the diagonal, such as (1, −1), leaves the rectangle through its long side while staying inside the ellipse.`}
      controls={
        <>
          <NumberField
            label="false-alarm rate α"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.001}
            max={0.2}
            step={0.001}
            ladder={[0.001, 0.01, 0.05]}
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
        { label: 'scores t₁, t₂', value: `${formatNumber(at.t1)}, ${formatNumber(at.t2)}` },
        { label: 'T² (limit)', value: `${formatNumber(at.T2)} (${formatNumber(split.t2Limit)})` },
        { label: 'Q (limit)', value: `${formatNumber(at.Q)} (${formatNumber(split.qLimit)})` },
        { label: 'd² (limit)', value: `${formatNumber(at.d2)} (${formatNumber(split.d2Limit)})` },
        { label: 'flagged by', value: flags.length > 0 ? flags.join(' and ') : 'neither' },
        {
          label: 'fitted λ₁, λ₂',
          value: `${formatNumber(split.monitor.eigenvalues[0])}, ${formatNumber(split.monitor.eigenvalues[1])}`,
        },
      ]}
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[[px, py]]}
              onChange={([p]) => p && set({ px: p[0], py: p[1] })}
              constrain={inBox([-5, 5], [-5, 5])}
              colour={t.tab2}
              labels={['test point']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
