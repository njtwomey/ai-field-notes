import { useCallback, useMemo, useState } from 'react'
import { cholesky } from 'omai-engine/numerics/linalg'
import { linspace, toArray, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, type Curve } from 'omai-render/charts'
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
import { frechet2d, type Cov, type Vec } from '../_shared/fid'

const RANGE: [number, number] = [-5, 5]
const ANGLES = toFlat(linspace(0, 2 * Math.PI, 97))
const REAL_MEAN: Vec = [0, 0]
const REAL_COV: Cov = [
  [1, 0.5],
  [0.5, 1],
]

const cov = (s1: number, s2: number, rho: number): Cov => [
  [s1 * s1, rho * s1 * s2],
  [rho * s1 * s2, s2 * s2],
]

/** The contour of a 2-D Gaussian at `radius` standard deviations: the unit circle through its Cholesky factor. */
function contour(name: string, mean: Vec, c: Cov, radius: number, style: Partial<Curve>): Curve {
  const l = toArray(cholesky(c)) as number[][]
  const pts = ANGLES.map((t) => {
    const [a, b] = [radius * Math.cos(t), radius * Math.sin(t)]
    return [mean[0] + l[0][0] * a, mean[1] + l[1][0] * a + l[1][1] * b]
  })
  return { name, x: pts.map((p) => p[0]), y: pts.map((p) => p[1]), width: 2, ...style }
}

/**
 * A "real" feature distribution (fixed) and a "generated" one whose mean is dragged and whose covariance is set by
 * sliders. FID splits into a mean term and a covariance term; collapsing the generated spread (mode collapse) raises
 * the covariance term even when the means agree.
 */
export function FidGaussians() {
  const tk = useTokens()
  const [mean, setMean] = useState<Vec>([1, 0.5])
  const { values, set } = useParams({ s1: 1.2, s2: 0.8, rho: 0 })
  const { s1, s2, rho } = values

  const gen = useMemo(() => cov(s1, s2, rho), [s1, s2, rho])
  const r = useMemo(() => frechet2d(REAL_MEAN, REAL_COV, mean, gen), [mean, gen])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            contour('real', REAL_MEAN, REAL_COV, 1, { colour: tk.tab0 }),
            contour('real', REAL_MEAN, REAL_COV, 2, { colour: tk.tab0, dash: 'dashed' }),
            contour('generated', mean, gen, 1, { colour: tk.tab1 }),
            contour('generated', mean, gen, 2, { colour: tk.tab1, dash: 'dashed' }),
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'feature 1', limits: RANGE },
          y: { label: 'feature 2', limits: RANGE },
        },
      ),
    [mean, gen, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The Fréchet distance between two Gaussians"
      caption="FID fits a Gaussian to the features of real images and another to the features of generated ones, and measures the Fréchet distance between them. Here the features are two-dimensional so the Gaussians can be drawn: real in blue and generated in orange, solid lines are $1\sigma$ contours, dashed $2\sigma$. Drag the generated mean or change its spread. The mean term is the squared distance between centres; the covariance term is zero only when the covariances match, so shrinking the generated spread (as in mode collapse) is penalised even with identical means."
      controls={
        <>
          <NumberField
            label="generated $\sigma_1$"
            value={s1}
            onChange={(v) => set({ s1: v })}
            min={0.1}
            max={2.5}
            step={0.05}
          />
          <NumberField
            label="generated $\sigma_2$"
            value={s2}
            onChange={(v) => set({ s2: v })}
            min={0.1}
            max={2.5}
            step={0.05}
          />
          <NumberField
            label="generated correlation $\rho$"
            value={rho}
            onChange={(v) => set({ rho: v })}
            min={-0.95}
            max={0.95}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: 'mean term ‖μ₁ − μ₂‖²', value: formatNumber(r.meanTerm) },
        { label: 'covariance term', value: formatNumber(r.covTerm) },
        { label: 'FID', value: formatNumber(r.fid) },
      ]}
    >
      <div className="mx-auto w-full max-w-md">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[mean]}
              constrain={inBox([-4, 4], [-4, 4])}
              onChange={(pts) => {
                const p = pts[0]
                if (p) setMean([p[0], p[1]])
              }}
              colour={tk.tab1}
              labels={['generated mean']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
