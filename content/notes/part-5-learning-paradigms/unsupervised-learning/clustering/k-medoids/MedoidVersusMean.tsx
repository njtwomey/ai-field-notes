import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, type Curve, type PointSet } from 'omai-render/charts'
import type { Figure, Range } from 'omai-render/figure'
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
import { DISSIMILARITY_OPTIONS, medoidsAndMeans, twoBlobs, type Dissimilarity, type Vec2 } from '../_shared/medoids'

const X_RANGE: Range = [-4, 12]
const Y_RANGE: Range = [-4, 30]

/** How far the centres moved: for each centre fitted without the outlier, the distance to the nearest centre with it. */
function moved(before: Vec2[], after: Vec2[]): number {
  return Math.max(...before.map((b) => Math.min(...after.map((a) => Math.hypot(a[0] - b[0], a[1] - b[1])))))
}

/**
 * Two blobs and one movable point. k-medoids (PAM) and k-means with k = 2 are refitted at every position of the point;
 * the medoids are data points, the k-means centres are means.
 */
export function MedoidVersusMean() {
  const t = useTokens()
  const { values, set } = useParams({ ox: 6, oy: 12, seed: 1, metric: 'euclidean' as Dissimilarity })
  const blobs = useMemo(() => twoBlobs(values.seed), [values.seed])
  const outlier: Vec2 = [values.ox, values.oy]
  const base = useMemo(() => medoidsAndMeans(blobs, 2, values.metric, values.seed), [blobs, values.metric, values.seed])
  const fit = useMemo(
    () => medoidsAndMeans([...blobs, [values.ox, values.oy]], 2, values.metric, values.seed),
    [blobs, values.ox, values.oy, values.metric, values.seed],
  )
  const meanShift = moved(base.means, fit.means)
  const medoidShift = moved(base.medoids, fit.medoids)

  const build = useCallback(
    (fig: Figure) => {
      const all = [...blobs, outlier]
      const sets: PointSet[] = [0, 1].flatMap((j) => {
        const idx = blobs.flatMap((_, i) => (fit.medoidLabels[i] === j ? [i] : []))
        return idx.length
          ? [
              {
                name: `medoid cluster ${j + 1}`,
                x: idx.map((i) => all[i][0]),
                y: idx.map((i) => all[i][1]),
                colour: [t.tab0, t.tab1][j],
                size: 6,
              },
            ]
          : []
      })
      // A dashed segment from each k-means centre fitted without the outlier to the nearest centre fitted with it,
      // the segments separated by a gap (NaN) so they form one curve.
      const near = (b: Vec2) =>
        fit.means.reduce((best, c) =>
          Math.hypot(c[0] - b[0], c[1] - b[1]) < Math.hypot(best[0] - b[0], best[1] - b[1]) ? c : best,
        )
      const trail: Curve = {
        name: 'k-means centre moved',
        x: base.means.flatMap((b) => [b[0], near(b)[0], NaN]),
        y: base.means.flatMap((b) => [b[1], near(b)[1], NaN]),
        colour: t.tab2,
        width: 1.5,
        dash: 'dashed',
      }
      return cartesian(
        [
          ...(sets.length ? [points(sets)] : []),
          lines([trail]),
          points([
            {
              name: 'without the outlier',
              x: base.means.map((c) => c[0]),
              y: base.means.map((c) => c[1]),
              colour: t.muted,
              symbol: 'cross',
              size: 12,
            },
            {
              name: 'k-means centres',
              x: fit.means.map((c) => c[0]),
              y: fit.means.map((c) => c[1]),
              colour: t.tab2,
              symbol: 'triangle',
              size: 14,
            },
            {
              name: 'medoids',
              x: fit.medoids.map((c) => c[0]),
              y: fit.medoids.map((c) => c[1]),
              colour: t.fg,
              symbol: 'diamond',
              size: 16,
            },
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
    [blobs, outlier, base, fit, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One outlier against a mean and a medoid"
      caption="Two blobs of 20 points and one extra point, the outlier, which can be dragged anywhere. k-means (green triangles) and k-medoids by PAM (ink diamonds) are refitted with $k = 2$ at every position; grey crosses mark the k-means centres without the outlier, and dashed green lines show how far each centre has moved. Points are coloured by their medoid (blue and orange). While the outlier belongs to the right blob, that blob's k-means centre is the mean of 21 points and moves 1/21 of every step the outlier takes; the medoids stay on points of the blobs. Far enough away the outlier takes a k-means centre of its own and k-means merges the two blobs, while PAM, which pays the distance and not its square, still keeps them apart."
      controls={
        <>
          <Select
            label="dissimilarity"
            width="auto"
            value={values.metric}
            options={DISSIMILARITY_OPTIONS}
            onChange={(v) => set({ metric: v })}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={1} max={99} integer />
        </>
      }
      readouts={[
        { label: 'outlier', value: `(${formatNumber(values.ox)}, ${formatNumber(values.oy)})` },
        { label: 'largest k-means centre move', value: formatNumber(meanShift) },
        { label: 'largest medoid move', value: formatNumber(medoidShift) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 420}
        narrowAspect={0.9}
        build={build}
        overlay={
          <DraggablePoints
            points={[outlier]}
            constrain={inBox(X_RANGE, Y_RANGE)}
            colour={t.tab3}
            labels={['outlier']}
            onChange={(pts) => {
              const p = pts[0]
              if (p) set({ ox: Math.round(p[0] * 10) / 10, oy: Math.round(p[1] * 10) / 10 })
            }}
          />
        }
      />
    </FigureFrame>
  )
}
