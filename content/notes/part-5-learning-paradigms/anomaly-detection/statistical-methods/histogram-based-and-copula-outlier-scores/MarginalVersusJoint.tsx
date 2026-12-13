import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, points } from 'omai-render/charts'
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
import { hbos as hbosDetector } from 'omai-engine/anomaly'
import { covarianceEstimator, squaredMahalanobis } from 'omai-engine/covariance'
import { toFlat } from 'omai-engine/tensor'
import { gaussianRows, ranks, tailProbabilityScorer, type Matrix } from '../_shared/statistical-outliers'

const N = 300
/** The clean data's covariance: unit variances, correlation 0.8. */
const SIGMA: Matrix = [
  [1, 0.8],
  [0.8, 1],
]
const LIMITS: [number, number] = [-4.5, 4.5]
const G = 60
const GX = Array.from({ length: G }, (_, j) => LIMITS[0] + ((j + 0.5) * (LIMITS[1] - LIMITS[0])) / G)
const GRID = GX.flatMap((gy) => GX.map((gx) => [gx, gy]))
const SCORES = [
  { value: 'hbos', label: 'HBOS (histograms)' },
  { value: 'ecod', label: 'ECOD / COPOD (empirical tails)' },
  { value: 'mahalanobis', label: 'squared Mahalanobis distance' },
] as const
type ScoreKey = (typeof SCORES)[number]['value']
const NAMES: Record<ScoreKey, string> = { hbos: 'HBOS', ecod: 'ECOD', mahalanobis: 'Mahalanobis' }

/**
 * Per-feature tail scores (HBOS, ECOD) against the squared Mahalanobis distance on correlated Gaussian data with two
 * planted points: one extreme on both features along the correlation, one ordinary on each feature but off the
 * diagonal.
 */
export function MarginalVersusJoint() {
  const t = useTokens()
  const { values, set } = useParams({
    ax: 3.4,
    ay: 3.1,
    bx: 1.5,
    by: -1.5,
    bins: 15,
    seed: 3,
    score: 'hbos' as ScoreKey,
  })
  const { ax, ay, bx, by, bins, seed, score } = values
  const clean = useMemo(() => gaussianRows(seed, N, SIGMA), [seed])

  const fit = useMemo(() => {
    const x = [...clean, [ax, ay], [bx, by]]
    const fitted = hbosDetector({ bins }).fit({ x })
    const hbos = (rows: Matrix) => toFlat(fitted.scoreSamples(rows))
    const tails = tailProbabilityScorer(x)
    const cov = covarianceEstimator({ method: 'empirical' }).fit({ x }).params
    const maha = (rows: Matrix) => squaredMahalanobis(rows, cov.location, cov.precision)
    const train: Record<ScoreKey, number[]> = { hbos: hbos(x), ecod: tails(x, true), mahalanobis: maha(x) }
    const grid: Record<ScoreKey, number[]> = { hbos: hbos(GRID), ecod: tails(GRID, false), mahalanobis: maha(GRID) }
    const rank = {
      hbos: ranks(train.hbos),
      ecod: ranks(train.ecod),
      mahalanobis: ranks(train.mahalanobis),
    }
    return { train, grid, rank }
  }, [clean, ax, ay, bx, by, bins])

  const ramp = useMemo(() => [...palette.sequential], [])
  const build = useCallback(
    (fig: Figure) => {
      const field = fit.grid[score]
      const top = Math.max(...fit.train[score])
      const z = GX.map((_, i) => field.slice(i * G, (i + 1) * G))
      return cartesian(
        [
          heatmap(z, { x: GX, y: GX, ramp, range: [0, top], label: NAMES[score], opacity: 0.85 }),
          points([
            { name: 'data', x: clean.map((r) => r[0]), y: clean.map((r) => r[1]), colour: t.fg, size: 3, opacity: 0.5 },
            {
              x: [ax, bx],
              y: [ay, by],
              symbol: 'none',
              labels: ['A', 'B'],
              labelOffset: [10, -10] as [number, number],
              labelWeight: 'bold',
            },
          ]),
        ],
        { figure: fig, aspect: 'equal', x: { label: 'x₁', limits: LIMITS }, y: { label: 'x₂', limits: LIMITS } },
      )
    },
    [fit, score, ramp, clean, ax, ay, bx, by, t],
  )

  const rankOf = (k: ScoreKey) => `A ${fit.rank[k][N]}, B ${fit.rank[k][N + 1]}`
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Per-feature scores see A but not B"
      caption={`${N} points from a Gaussian with unit variances and correlation 0.8, plus two draggable points. A is extreme on both features, along the correlation. B is unremarkable on each feature alone but lies across the short axis, where the joint density is tiny. The shading is the chosen score over the plane, fitted on all ${N + 2} points; colour saturates at the largest score in the data. HBOS and ECOD add up one score per feature, so their contours are boxes aligned with the axes and B sits in a pale region. The Mahalanobis distance uses the correlation, so its contours are ellipses and B scores higher than A. Ranks count from 1, the most anomalous of the ${N + 2} points.`}
      controls={
        <>
          <Select label="score" value={score} options={SCORES} onChange={(v) => set({ score: v })} />
          <NumberField
            label="histogram bins"
            value={bins}
            onChange={(v) => set({ bins: v })}
            min={2}
            max={60}
            step={1}
            integer
            ladder={[5, 10, 17, 30]}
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
        { label: 'HBOS rank', value: rankOf('hbos') },
        { label: 'ECOD rank', value: rankOf('ecod') },
        { label: 'Mahalanobis rank', value: rankOf('mahalanobis') },
      ]}
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[
                [ax, ay],
                [bx, by],
              ]}
              onChange={([a, b]) => set({ ax: a?.[0] ?? ax, ay: a?.[1] ?? ay, bx: b?.[0] ?? bx, by: b?.[1] ?? by })}
              constrain={inBox([-4.3, 4.3], [-4.3, 4.3])}
              colour={t.tab3}
              labels={['point A', 'point B']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
