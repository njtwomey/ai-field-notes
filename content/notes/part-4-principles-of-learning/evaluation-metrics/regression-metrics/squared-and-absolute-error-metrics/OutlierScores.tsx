import { useCallback, useMemo, useState } from 'react'
import { Generator } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggablePoints, FigureFrame, inBox, ResponsiveChart, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Button } from '@/components/ui/button'
import { concordance, mae, mse, pearson, r2, spearman } from './scores'

const RANGE: [number, number] = [0, 12]
// Fourteen well-predicted points: predictions scatter around the truth with standard deviation 0.5.
const BASE = (() => {
  const g = new Generator(11)
  return Array.from({ length: 14 }, (_, i) => {
    const truth = 1 + (8 * i) / 13
    return { truth, pred: truth + 0.5 * item(g.normal([])) }
  })
})()
const BASE_X = BASE.map((b) => b.truth)
const BASE_Y = BASE.map((b) => b.pred)

const PRESETS: { label: string; at: [number, number] }[] = [
  { label: 'On the line', at: [5, 5] },
  { label: 'Far off the line', at: [3, 10] },
  { label: 'Far along the line', at: [11.5, 11.5] },
  { label: 'Large miss, same rank', at: [9.2, 12] },
]

/**
 * One draggable prediction among fourteen good ones. Squared-error scores, R² and Pearson's r react strongly when it
 * leaves the line; MAE grows only linearly; Spearman's ρ changes only when the point's rank order changes.
 */
export function OutlierScores() {
  const tk = useTokens()
  const [point, setPoint] = useState<[number, number]>([3, 10])

  const r = useMemo(() => {
    const score = (y: number[], p: number[]) => ({
      mse: mse(y, p),
      mae: mae(y, p),
      r2: r2(y, p),
      pearson: pearson(y, p),
      spearman: spearman(y, p),
      ccc: concordance(y, p),
    })
    return { without: score(BASE_X, BASE_Y), with: score([...BASE_X, point[0]], [...BASE_Y, point[1]]) }
  }, [point])

  const pair = (key: keyof typeof r.with) => `${formatNumber(r.with[key])} (${formatNumber(r.without[key])})`

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'perfect prediction',
              x: RANGE,
              y: RANGE,
              colour: tk.muted,
              dash: 'dashed',
              width: 1,
              opacity: 0.7,
            },
          ]),
          points([{ name: 'predictions', x: BASE_X, y: BASE_Y, colour: tk.tab0 }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'true value y', limits: RANGE },
          y: { label: 'prediction ŷ', limits: RANGE },
        },
      ),
    [tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One prediction, six scores"
      caption="Each point is a prediction plotted against the true value; the dashed line is perfect prediction. Drag the movable prediction. Mean squared error, $R^2$, Pearson's $r$ and the concordance coefficient all react sharply when it leaves the line, because they square the miss. Mean absolute error grows only in proportion. Spearman's $\rho$ changes only when the point's rank among the predictions changes. Values in brackets are the scores without the movable point."
      controls={
        <div className="flex flex-wrap gap-2">
          {PRESETS.map((p) => (
            <Button variant="outline" size="sm" key={p.label} onClick={() => setPoint(p.at)}>
              {p.label}
            </Button>
          ))}
        </div>
      }
      readouts={[
        { label: 'MSE', value: pair('mse') },
        {
          label: 'RMSE',
          value: `${formatNumber(Math.sqrt(r.with.mse))} (${formatNumber(Math.sqrt(r.without.mse))})`,
        },
        { label: 'MAE', value: pair('mae') },
        { label: 'R²', value: pair('r2') },
        { label: 'Pearson r', value: pair('pearson') },
        { label: 'Spearman ρ', value: pair('spearman') },
        { label: 'concordance', value: pair('ccc') },
      ]}
    >
      <div className="mx-auto w-full max-w-lg">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[point]}
              constrain={inBox(RANGE, RANGE)}
              onChange={(pts) => {
                const p = pts[0]
                if (p) setPoint([p[0], p[1]])
              }}
              colour={tk.tab1}
              labels={['movable prediction']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
