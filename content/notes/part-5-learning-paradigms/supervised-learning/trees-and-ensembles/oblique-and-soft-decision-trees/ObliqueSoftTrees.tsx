import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, contours, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  onCircle,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { MEAN_RADIUS, OBLIQUE_BOX, OBLIQUE_GRID, type ObliqueInput, type ObliqueResult } from '../_shared/oblique'

const LIMITS: [number, number] = [-OBLIQUE_BOX, OBLIQUE_BOX]
const rows = (flat: readonly number[]) =>
  OBLIQUE_GRID.map((_, r) => flat.slice(r * OBLIQUE_GRID.length, (r + 1) * OBLIQUE_GRID.length))

/**
 * Two Gaussian classes separated by a line at a draggable angle, with three depth-2 trees: axis-aligned, oblique (a
 * logistic regression at each node) and soft (the oblique tree refined by gradient descent at a temperature).
 */
export function ObliqueSoftTrees() {
  const t = useTokens()
  const { values, set } = useParams({ angle: 0.8, temperature: 0.3, n: 200, seed: 1 })
  const { angle, temperature, n, seed } = values
  const input = useMemo((): ObliqueInput => ({ angle, temperature, n, seed }), [angle, temperature, n, seed])
  const stages = useMemo(
    () => [
      contentStage<undefined, ObliqueResult>({
        name: 'fitting the three trees',
        module: 'trees-and-ensembles/_shared/oblique',
        fn: 'study',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<ObliqueResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<ObliqueResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const run = finished ?? last

  const build = useCallback(
    (fig: Figure) => {
      const axes = {
        figure: fig,
        aspect: 'equal' as const,
        x: { label: '$x_1$', limits: LIMITS },
        y: { label: '$x_2$', limits: LIMITS },
      }
      if (run === undefined) return cartesian([], axes)
      const byClass = [0, 1].map((c) => {
        const idx = run.y.flatMap((y, i) => (y === c ? [i] : []))
        return { x: idx.map((i) => run.x[i][0]), y: idx.map((i) => run.x[i][1]) }
      })
      // The Bayes boundary is the line through the origin perpendicular to the class means.
      const s = [-2 * OBLIQUE_BOX, 2 * OBLIQUE_BOX]
      return cartesian(
        [
          heatmap(rows(run.softGrid.map((p) => p - 0.5)), {
            x: OBLIQUE_GRID,
            y: OBLIQUE_GRID,
            smooth: 'bilinear',
            ramp: [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
            range: [-0.5, 0.5],
            centre: 0,
            label: 'soft tree: $P(\\text{class 1}) - \\tfrac{1}{2}$',
            opacity: 0.75,
          }),
          contours(rows(run.axisGrid), {
            x: OBLIQUE_GRID,
            y: OBLIQUE_GRID,
            levels: [0.5],
            colour: t.tab2,
            width: 2,
            labels: false,
            name: 'axis-aligned tree, depth 2',
          }),
          contours(rows(run.obliqueGrid), {
            x: OBLIQUE_GRID,
            y: OBLIQUE_GRID,
            levels: [0.5],
            colour: t.tab3,
            width: 2,
            labels: false,
            name: 'oblique tree, depth 2',
          }),
          lines([
            {
              name: 'Bayes boundary',
              x: s.map((v) => -v * Math.sin(angle)),
              y: s.map((v) => v * Math.cos(angle)),
              colour: t.fg,
              width: 1.2,
              dash: 'dashed',
            },
          ]),
          points([
            { name: 'class 0', ...byClass[0], colour: t.tab0, size: 4 },
            { name: 'class 1', ...byClass[1], colour: t.tab1, size: 4 },
          ]),
        ],
        axes,
      )
    },
    [run, angle, t],
  )

  const a = run?.accuracy
  const status = job.phase === 'running' ? ' (fitting…)' : ''
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Axis-aligned, oblique and soft trees"
      caption={`${n} points from two Gaussian classes (class 0 blue, class 1 orange) whose Bayes boundary (dashed ink) is a line at an angle; drag the handle, the mean of class 1, to rotate it. Three trees of depth 2 are fitted. The axis-aligned CART tree (omai's decisionTreeClassifier, green) can only approximate a tilted line by a staircase of at most four rectangles. The oblique tree (omai's obliqueTreeClassifier, amber) fits a logistic regression at each node and cuts along its direction where the Gini impurity is least, so one split already follows the line. The shading is a soft tree (omai's softTreeClassifier): it starts from the oblique tree, sends each point right with probability $\\sigma((\\mathbf{w}^\\top \\mathbf{x} - t)/T)$, and is refined by L-BFGS on the log loss with $T$ fixed; the shading runs from blue (class 0) to red (class 1). A small temperature $T$ makes the soft tree nearly hard and its gradients nearly zero away from the boundaries; a large one blurs the leaves together.${status}`}
      controls={
        <>
          <NumberField
            label="temperature $T$"
            value={temperature}
            onChange={(v) => set({ temperature: v })}
            min={0.02}
            max={3}
            step={0.01}
            ladder={[0.05, 0.3, 1, 3]}
          />
          <NumberField
            label="training points $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={40}
            max={800}
            step={1}
            integer
            ladder={[50, 200, 800]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} step={1} integer />
        </>
      }
      readouts={[
        { label: 'angle of the boundary normal', value: `${Math.round((angle * 180) / Math.PI)}°` },
        { label: 'test accuracy, axis-aligned depth 2', value: a ? formatNumber(a.axis2) : '…' },
        {
          label: `test accuracy, axis-aligned depth 6 (${run?.axis6Leaves ?? '…'} leaves)`,
          value: a ? formatNumber(a.axis6) : '…',
        },
        { label: 'test accuracy, oblique depth 2', value: a ? formatNumber(a.oblique) : '…' },
        { label: 'test accuracy, soft depth 2', value: a ? formatNumber(a.soft) : '…' },
        { label: 'Bayes accuracy', value: a ? formatNumber(a.bayes) : '…' },
      ]}
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart
          square
          build={build}
          overlay={
            <DraggablePoints
              points={[[MEAN_RADIUS * Math.cos(angle), MEAN_RADIUS * Math.sin(angle)]]}
              constrain={onCircle([0, 0], MEAN_RADIUS)}
              onChange={(pts) => {
                const p = pts[0]
                if (p) set({ angle: Number(Math.atan2(p[1], p[0]).toFixed(3)) })
              }}
              colour={t.tab4}
              labels={['mean of class 1']}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
