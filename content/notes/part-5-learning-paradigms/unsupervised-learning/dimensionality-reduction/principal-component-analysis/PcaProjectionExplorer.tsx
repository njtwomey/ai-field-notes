import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, vectorField } from 'omai-render/charts'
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
import { pca } from 'omai-engine/decomposition'
import { multivariateNormal } from 'omai-engine/dists'
import { keyFromPath } from 'omai-engine/random'
import { toArray, toFlat } from 'omai-engine/tensor'
import { slotColour } from '../../_shared/charts'

type Vec2 = [number, number]
const LIMIT = 6
const inPlot = inBox([-LIMIT, LIMIT], [-LIMIT, LIMIT])

export function PcaProjectionExplorer() {
  const { values, set } = useParams({ angle: 0.5, ratio: 0.3, qx: 2, qy: -1 })
  const { angle, ratio } = values
  const query = useMemo((): Vec2 => [values.qx, values.qy], [values.qx, values.qy])
  const tk = useTokens()

  const data = useMemo(() => {
    // Gaussian cloud with standard deviations 2 and 2*ratio along axes rotated by `angle`
    const c = Math.cos(angle)
    const s = Math.sin(angle)
    const [a, b] = [4, 4 * ratio * ratio]
    const cov = [
      [a * c * c + b * s * s, (a - b) * c * s],
      [(a - b) * c * s, a * s * s + b * c * c],
    ]
    // One key for every shape, so the cloud deforms smoothly as the sliders move (x = mean + L ε with fixed ε).
    const x = toArray(multivariateNormal([1, 0.5], { covariance: cov }).sample(keyFromPath(0, 'pca/2d/cloud'), [200]))
    return { x: x as number[][] }
  }, [angle, ratio])

  const full = useMemo(() => pca.fit({ x: data.x }), [data])
  const one = useMemo(() => pca.with({ nComponents: 1 }).fit({ x: data.x }), [data])

  const mean = full.params.mean as Vec2
  const comps = full.params.components
  const sd = full.params.explainedVariance.map(Math.sqrt)
  const tips = comps.map((c, j): Vec2 => [mean[0] + 2 * sd[j] * c[0], mean[1] + 2 * sd[j] * c[1]])

  const q = [query]
  const score = toFlat(one.transform(q))[0]
  const back = toFlat(one.inverseTransform(one.transform(q))) as Vec2

  const cloud = useMemo(() => {
    const rows = data.x
    return { x: rows.map((r) => r[0]), y: rows.map((r) => r[1]) }
  }, [data])

  const reconstructionError = Math.hypot(query[0] - back[0], query[1] - back[1])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'data points', ...cloud, colour: tk.muted, opacity: 0.7 }]),
          ...tips.map((tip, j) =>
            vectorField([{ from: mean, to: tip, magnitude: 1 }], { colour: slotColour(tk, j + 2), head: 10, width: 2 }),
          ),
          points([
            {
              x: tips.map((p) => p[0]),
              y: tips.map((p) => p[1]),
              labels: tips.map((_, j) => `PC${j + 1}`),
              symbol: 'none',
              labelOffset: [6, -10],
            },
          ]),
          lines([
            {
              name: 'projection residual',
              x: [query[0], back[0]],
              y: [query[1], back[1]],
              colour: tk.tab1,
              dash: 'dashed',
              width: 2,
            },
          ]),
          points([
            { name: 'reconstruction', x: [back[0]], y: [back[1]], colour: tk.fg, symbol: 'diamond', size: 14 },
            {
              x: [query[0]],
              y: [query[1]],
              labels: ['query $q$'],
              symbol: 'none',
              labelOffset: [8, -12],
              labelColour: tk.fg,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-LIMIT, LIMIT] },
          y: { label: '$x_2$', limits: [-LIMIT, LIMIT] },
        },
      ),
    [cloud, tips, mean, query, back, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="PCA axes and orthogonal projection of a 2D cloud"
      purpose="The principal axes are the eigenvectors of the sample covariance matrix, scaled by standard deviation; orthogonal projection onto PC1 retains maximal variance while minimising squared residual error."
      controls={
        <>
          <NumberField
            label="orientation (rad)"
            value={angle}
            onChange={(v) => set({ angle: Math.max(-1.5, Math.min(1.5, v)) })}
            min={-1.5}
            max={1.5}
            step={0.1}
            ladder={[-1.0, -0.5, 0, 0.5, 1.0]}
          />
          <NumberField
            label="minor / major spread"
            value={ratio}
            onChange={(v) => set({ ratio: Math.max(0.05, Math.min(1.0, v)) })}
            min={0.05}
            max={1.0}
            step={0.05}
            ladder={[0.1, 0.2, 0.3, 0.5, 0.8, 1.0]}
          />
        </>
      }
      readouts={[
        {
          label: 'explained variance ratio (PC1, PC2)',
          value: full.params.explainedVarianceRatio.map((v) => v.toFixed(3)).join(', '),
        },
        { label: 'PC1 score of query $q$', value: score.toFixed(3) },
        { label: 'reconstruction error $\\lVert q - \\hat{q} \\rVert_2$', value: reconstructionError.toFixed(3) },
      ]}
      caption="200 points (grey) from a Gaussian whose spread and orientation the controls set. The principal component arrows (green for PC1, amber for PC2) run two standard deviations along each eigenvector from the sample mean. Drag the blue query point $q$: its orthogonal projection onto PC1, the one-component reconstruction $\hat{q}$ (ink diamond), joins $q$ by the dashed orange residual. As the spread ratio approaches 1 (isotropic data), the explained variance ratio of PC1 approaches 0.5 and the axes lose any preferred direction."
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[query]}
              constrain={inPlot}
              colour={tk.tab0}
              labels={['query q']}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ qx: p[0], qy: p[1] })
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
