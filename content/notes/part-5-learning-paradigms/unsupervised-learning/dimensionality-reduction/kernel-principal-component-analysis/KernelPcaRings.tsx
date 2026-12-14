import { useCallback, useMemo } from 'react'
import { cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, useHeldRange } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { gram, kernelPca, rbfKernel } from 'omai-engine/kernels'
import { toArray, toFlat } from 'omai-engine/tensor'
import { groupedPoints } from '../../_shared/charts'
import { rings } from '../../_shared/datasets'
import { linearSplitAccuracy } from '../../_shared/manifold'

const N = 150
const NAMES = ['outer ring', 'inner ring']

export function KernelPcaRings() {
  const data = useMemo(() => rings(N, 0.3, 0.05, 4), [])
  const { values: state, set } = useParams({ sigma: 0.35 })
  const tk = useTokens()
  const fit = useMemo(() => {
    // Kernel PCA with the Gaussian kernel exp(−‖x − x′‖² / 2σ²): every component, for the share of variance.
    const kp = kernelPca(gram(rbfKernel({ lengthScale: state.sigma }), data.points))
    const values = toFlat(kp.eigenvalues)
    const y = (toArray(kp.projections) as number[][]).map((r) => [r[0], r[1]])
    const total = values.reduce((s, v) => s + Math.max(v, 0), 0)
    return { y, share: (values[0] + values[1]) / total, accuracy: linearSplitAccuracy(y, data.labels) }
  }, [data, state.sigma])
  const inputAccuracy = useMemo(() => linearSplitAccuracy(data.points, data.labels), [data])

  const xRange = useHeldRange(fitRange(fit.y.map((p) => p[0])))
  const yRange = useHeldRange(fitRange(fit.y.map((p) => p[1])))

  const buildData = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points(
            groupedPoints(
              tk,
              data.points.map((p) => p[0]),
              data.points.map((p) => p[1]),
              data.labels,
              NAMES,
            ),
          ),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-1.3, 1.3] },
          y: { label: '$x_2$', limits: [-1.3, 1.3] },
        },
      ),
    [data, tk],
  )
  const buildKpca = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points(
            groupedPoints(
              tk,
              fit.y.map((p) => p[0]),
              fit.y.map((p) => p[1]),
              data.labels,
              NAMES,
            ),
          ),
        ],
        { figure: fig, x: { label: 'kernel PC 1', limits: xRange }, y: { label: 'kernel PC 2', limits: yRange } },
      ),
    [fit, data, xRange, yRange, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Kernel PCA separates two rings"
      controls={
        <NumberField
          label="$\sigma$ (kernel width)"
          value={state.sigma}
          onChange={(sigma) => set({ sigma })}
          min={0.05}
          max={2}
          step={0.05}
        />
      }
      caption="Left: two concentric rings in the plane; no straight line separates them. Right: the first two kernel principal components with a Gaussian kernel of width $\sigma$. For $\sigma$ from 0.25 to 0.6 the rings fall on opposite sides of a line, and the best linear split is perfect. A very narrow kernel treats each small arc as its own feature; a very wide kernel is almost linear in the squared distances and returns a picture much like the input."
      readouts={[
        { label: 'best linear split, input', value: formatNumber(inputAccuracy) },
        { label: 'best linear split, kernel PCs 1–2', value: formatNumber(fit.accuracy) },
        { label: 'share of feature-space variance in PCs 1–2', value: formatNumber(fit.share) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildData} />
        <ResponsiveChart className="min-w-0" aspect={720 / 340} narrowAspect={350 / 340} build={buildKpca} />
      </div>
    </FigureFrame>
  )
}
