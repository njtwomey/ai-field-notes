import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, contours, heatmap, points } from 'omai-render/charts'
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
import {
  clusterData,
  fitDensityScore,
  GRID_X,
  GRID_Y,
  PLANTED,
  rankOf,
  type DensityKind,
  type Pt,
} from '../_shared/densityModel'

const NORMAL = clusterData()
const N = NORMAL.length
const MODELS: { value: DensityKind; label: string }[] = [
  { value: 'mixture', label: 'Gaussian mixture' },
  { value: 'kde', label: 'kernel density' },
]
const BOX = inBox([GRID_X[0], GRID_X[GRID_X.length - 1]], [GRID_Y[0], GRID_Y[GRID_Y.length - 1]])

/**
 * Negative log density of a Gaussian mixture or a kernel estimate fitted to three clusters and eight planted anomalies,
 * with the threshold that flags a contamination fraction of the training points drawn as a contour.
 */
export function LikelihoodThreshold() {
  const t = useTokens()
  const { values, set } = useParams({
    kind: 'mixture' as DensityKind,
    components: 3,
    bandwidth: 0.25,
    contamination: 0.05,
    anomalies: PLANTED as number[][],
  })
  const { kind, components, bandwidth, contamination, anomalies } = values

  const planted = useMemo(() => anomalies.map((p): Pt => [p[0], p[1]]), [anomalies])
  const fit = useMemo(
    () => fitDensityScore([...NORMAL, ...planted], { kind, components, bandwidth, contamination }),
    [planted, kind, components, bandwidth, contamination],
  )
  const flaggedPlanted = fit.flagged.slice(N).filter(Boolean).length
  const flaggedNormal = fit.flagged.slice(0, N).filter(Boolean).length

  const build = useCallback(
    (fig: Figure) => {
      const rows = [...NORMAL, ...planted]
      const flagged = rows.filter((_, i) => fit.flagged[i])
      return cartesian(
        [
          heatmap(fit.grid, {
            x: GRID_X,
            y: GRID_Y,
            ramp: palette.sequential,
            range: [1, 14],
            label: 'negative log density',
          }),
          contours(fit.grid, { x: GRID_X, y: GRID_Y, levels: [fit.tau], colour: t.fg, width: 2, labels: false }),
          points(
            [
              { name: 'normal', x: NORMAL.map((p) => p[0]), y: NORMAL.map((p) => p[1]), colour: t.tab0, size: 5 },
              { name: 'planted', x: planted.map((p) => p[0]), y: planted.map((p) => p[1]), colour: t.tab1, size: 7 },
              {
                name: 'flagged',
                x: flagged.map((p) => p[0]),
                y: flagged.map((p) => p[1]),
                colour: t.fg,
                symbol: 'diamond' as const,
                size: 13,
              },
            ].filter((s) => s.x.length > 0),
          ),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x₁', limits: [GRID_X[0], GRID_X[GRID_X.length - 1]] },
          y: { label: 'x₂', limits: [GRID_Y[0], GRID_Y[GRID_Y.length - 1]] },
        },
      )
    },
    [fit, planted, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Flagging the least likely points"
      caption="240 points in three Gaussian clusters (blue) and eight planted anomalies (orange), one of them in the empty middle of the triangle. A density model is fitted to all 248 points; the shading is its negative log density, darker where the model expects fewer points. The ink contour is the threshold that flags the chosen contamination fraction of the training points, and ink diamonds mark the flagged points. Drag the orange points. With one mixture component the middle anomaly sits near the fitted mean and gets the lowest score of all 248 points; with three components it is among the top six."
      controls={
        <>
          <Choice label="density model" value={kind} options={MODELS} onChange={(v) => set({ kind: v })} />
          {kind === 'mixture' ? (
            <NumberField
              label="components"
              value={components}
              onChange={(v) => set({ components: v })}
              min={1}
              max={8}
              step={1}
              integer
              ladder={[1, 3, 6]}
            />
          ) : (
            <NumberField
              label="bandwidth factor"
              value={bandwidth}
              onChange={(v) => set({ bandwidth: v })}
              min={0.05}
              max={1}
              step={0.05}
              ladder={[0.1, 0.25, 0.4]}
            />
          )}
          <NumberField
            label="contamination"
            value={contamination}
            onChange={(v) => set({ contamination: v })}
            min={0.01}
            max={0.2}
            step={0.01}
            ladder={[0.03, 0.05, 0.1]}
          />
        </>
      }
      readouts={[
        { label: 'threshold on −log p', value: formatNumber(fit.tau) },
        { label: 'planted points flagged', value: `${flaggedPlanted} of ${planted.length}` },
        { label: 'normal points flagged', value: `${flaggedNormal} of ${N}` },
        { label: 'rank of the middle anomaly', value: `${rankOf(fit.nll, N)} of ${N + planted.length}` },
      ]}
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={planted}
              colour={t.tab1}
              labels={planted.map((_, j) => `planted anomaly ${j + 1}`)}
              constrain={BOX}
              onChange={(pts) => set({ anomalies: pts.map((p) => [p[0], p[1]]) })}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
