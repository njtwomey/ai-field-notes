import { useCallback, useMemo, useState } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { contentStage } from '@/workers/stage'
import { ROBUST_GRID, type RobustInput, type RobustResult } from './likelihoods.stage'

const X_RANGE: [number, number] = [-5, 5]
const Y_RANGE: [number, number] = [-3.5, 3.5]
const NOISE = 0.15
const ELL = 1.2
const truth = (x: number) => Math.sin(x) + 0.2 * x
const TRUTH = ROBUST_GRID.map(truth)
/** Thirty points from the smooth function with Gaussian noise of sd 0.15. */
const BASE = (() => {
  const g = new Generator(keyFromPath(0, 21))
  const x = toFlat(g.uniform([30], -5, 5))
  const e = toFlat(g.normal([30]))
  return { x, y: x.map((v, i) => truth(v) + NOISE * e[i]) }
})()
const INITIAL: [number, number][] = [
  [-2, 2.5],
  [1, -2.4],
  [3.5, 2.8],
]
const rmse = (mean: readonly number[]) =>
  Math.sqrt(mean.reduce((s, m, i) => s + (m - TRUTH[i]) ** 2, 0) / Math.max(mean.length, 1))

/** The last finished result, kept while a new one runs. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** A Gaussian and a Student-t likelihood on the same data with three draggable outliers. */
export function RobustRegression() {
  const t = useTokens()
  const [outliers, setOutliers] = useState<[number, number][]>(INITIAL)
  const { values: state, set } = useParams({ df: 4 })

  const input = useMemo<RobustInput>(
    () => ({
      x: [...BASE.x, ...outliers.map((p) => p[0])],
      y: [...BASE.y, ...outliers.map((p) => p[1])],
      df: state.df,
      noise: NOISE,
      ell: ELL,
    }),
    [outliers, state.df],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, RobustResult>({
        name: 'fitting',
        module: 'non-gaussian-likelihood-gaussian-processes/likelihoods',
        fn: 'robustFits',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<RobustResult>({ stages, inputs: [input] })
  const r = useLastResult<RobustResult | null>(job.phase === 'done' ? job.result : undefined, null)
  const stale = job.phase === 'running'

  const build = useCallback(
    (fig: Figure) => {
      const opacity = stale ? 0.45 : 1
      const fits = r
        ? [
            band([
              {
                name: 'Gaussian ± 2 sd',
                x: ROBUST_GRID,
                lower: r.gaussian.mean.map((m, i) => m - 2 * r.gaussian.sd[i]),
                upper: r.gaussian.mean.map((m, i) => m + 2 * r.gaussian.sd[i]),
                colour: t.tab0,
                opacity: 0.12,
              },
              {
                name: 'Student-t ± 2 sd',
                x: ROBUST_GRID,
                lower: r.studentT.mean.map((m, i) => m - 2 * r.studentT.sd[i]),
                upper: r.studentT.mean.map((m, i) => m + 2 * r.studentT.sd[i]),
                colour: t.tab1,
                opacity: 0.18,
              },
            ]),
            lines([
              { name: 'Gaussian likelihood', x: ROBUST_GRID, y: r.gaussian.mean, colour: t.tab0, opacity },
              { name: 'Student-t likelihood', x: ROBUST_GRID, y: r.studentT.mean, colour: t.tab1, opacity },
            ]),
          ]
        : []
      return cartesian(
        [
          lines([{ name: 'true function', x: ROBUST_GRID, y: TRUTH, colour: t.muted, dash: 'dashed' }]),
          ...fits,
          points([{ name: 'data', x: BASE.x, y: BASE.y, colour: t.fg, size: 4 }]),
          points([
            {
              name: 'outliers (drag)',
              x: outliers.map((p) => p[0]),
              y: outliers.map((p) => p[1]),
              colour: t.fg,
              symbol: 'diamond',
              size: 8,
            },
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: X_RANGE }, y: { label: '$y$', limits: Y_RANGE } },
      )
    },
    [r, stale, outliers, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A Student-t likelihood ignores gross outliers"
      caption="Thirty points from $\sin(x) + 0.2x$ (dashed) with Gaussian noise of sd 0.15, plus three outliers (the green points) that can be dragged. Both GPs use the same squared exponential kernel ($\ell = 1.2$, $\sigma_f = 1$) and the same noise scale 0.15. The Gaussian likelihood bends toward every outlier, because a residual of 15 noise sds costs it a penalty quadratic in the residual. The Student-t likelihood's penalty grows only logarithmically, so a point far from the rest is explained as an outlier and barely moves the fit. Small degrees of freedom $\nu$ give the heaviest tails; as $\nu$ grows the Student-t fit approaches the Gaussian one."
      controls={
        <NumberField
          label="degrees of freedom $\nu$"
          value={state.df}
          onChange={(df) => set({ df })}
          min={1}
          max={200}
          step={0.5}
          ladder={[1, 2, 4, 8, 30, 200]}
          log
        />
      }
      readouts={[
        { label: 'Gaussian: RMSE to truth', value: r ? formatNumber(Number(rmse(r.gaussian.mean).toFixed(3))) : '…' },
        { label: 'Student-t: RMSE to truth', value: r ? formatNumber(Number(rmse(r.studentT.mean).toFixed(3))) : '…' },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 320}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggablePoints
            points={outliers}
            constrain={inBox(X_RANGE, Y_RANGE)}
            onChange={(pts) => setOutliers(pts.map((p) => [p[0], p[1]]))}
            colour={t.tab2}
            labels={['outlier 1', 'outlier 2', 'outlier 3']}
          />
        }
      />
    </FigureFrame>
  )
}
