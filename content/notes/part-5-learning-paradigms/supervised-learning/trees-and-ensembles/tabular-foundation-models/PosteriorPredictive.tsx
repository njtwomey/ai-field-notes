import { useCallback, useMemo, useState } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { boostedFit, PFN_GRID, PFN_RANGE, posteriorPredictive, priorDatasets } from '../_shared/pfn'

type Point = [number, number]
const START: Point[] = [
  [-2.2, -0.6],
  [-1.4, 0.4],
  [-0.5, 1.1],
  [0.3, 0.6],
  [1.2, -0.5],
  [1.9, -0.9],
]
const Y_RANGE: [number, number] = [-3, 3]

/** What a prior-data fitted network learns: datasets drawn from a prior, and the posterior predictive it approximates. */
export function PosteriorPredictive() {
  const t = useTokens()
  const { values, set } = useParams({ lengthScale: 0.8, noise: 0.1, seed: 1, showTrees: true as boolean })
  const [context, setContext] = useState<Point[]>(START)
  const prior = useMemo(
    () => ({ lengthScale: values.lengthScale, noise: values.noise }),
    [values.lengthScale, values.noise],
  )
  const synthetic = useMemo(() => priorDatasets(prior, 4, 10, values.seed), [prior, values.seed])
  const ppd = useMemo(() => posteriorPredictive(context, prior), [context, prior])
  const trees = useMemo(
    () => (values.showTrees ? boostedFit(context, values.seed) : []),
    [context, values.showTrees, values.seed],
  )

  const buildPrior = useCallback(
    (fig: Figure) => {
      const colours = [t.tab2, t.tab3, t.tab4, t.tab5]
      return cartesian(
        [
          lines(
            synthetic.curves.map((c, k) => ({
              name: `function ${k + 1}`,
              x: PFN_GRID,
              y: c,
              colour: colours[k],
              width: 1,
              opacity: 0.6,
            })),
          ),
          points(
            synthetic.x.map((x, k) => ({
              name: `dataset ${k + 1}`,
              x,
              y: synthetic.y[k],
              colour: colours[k],
              size: 5,
            })),
          ),
        ],
        { figure: fig, x: { label: '$x$', limits: PFN_RANGE }, y: { label: '$y$', limits: Y_RANGE } },
      )
    },
    [synthetic, t],
  )

  const buildPredict = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: 'posterior predictive: 90% interval',
              x: PFN_GRID,
              lower: ppd.lower,
              upper: ppd.upper,
              colour: t.tab0,
              opacity: 0.2,
            },
          ]),
          lines([
            { name: 'posterior predictive mean', x: PFN_GRID, y: ppd.mean, colour: t.tab0, width: 2.5 },
            ...(values.showTrees ? [{ name: 'boosted trees', x: PFN_GRID, y: trees, colour: t.tab1, width: 2 }] : []),
          ]),
          points([
            { name: 'context points', x: context.map((p) => p[0]), y: context.map((p) => p[1]), colour: t.fg, size: 8 },
          ]),
        ],
        { figure: fig, x: { label: '$x$', limits: PFN_RANGE }, y: { label: '$y$', limits: Y_RANGE } },
      ),
    [ppd, trees, context, values.showTrees, t],
  )

  const mid = PFN_GRID.length - 1
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The posterior predictive a prior-data fitted network learns"
      caption={`Left: four synthetic datasets from the prior that defines the network's training data. Each draws a function from a Gaussian process with a squared-exponential kernel of length-scale ${formatNumber(values.lengthScale)} (thin line), then ten noisy points from it, each dataset in its own colour. A prior-data fitted network is trained on millions of such datasets: it sees some points of each as context and learns to predict the rest. The loss it minimises is the expected negative log-likelihood of held-out points, whose minimiser is the posterior predictive distribution under the prior. Right: that distribution for the context points shown, computed exactly by omai's Gaussian-process regression with the kernel held fixed (blue mean and shaded 90% interval), with the context points as purple dots. A trained network returns an approximation of this curve in one forward pass, with no fitting. Beside it, omai's gradient boosting on the same six points (orange) gives a step function that is constant beyond the data and carries no uncertainty. Drag the context points; change the prior's length-scale to see how the prior alone decides how the network interpolates and extrapolates.`}
      controls={
        <>
          <NumberField
            label="prior length-scale"
            value={values.lengthScale}
            onChange={(v) => set({ lengthScale: v })}
            min={0.2}
            max={3}
            step={0.05}
            ladder={[0.3, 0.8, 2]}
          />
          <NumberField
            label="prior noise sd"
            value={values.noise}
            onChange={(v) => set({ noise: v })}
            min={0.01}
            max={1}
            step={0.01}
            ladder={[0.05, 0.1, 0.3]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={1} max={50} integer />
          <Toggle label="boosted trees" value={values.showTrees} onChange={(v) => set({ showTrees: v })} />
        </>
      }
      readouts={[
        { label: 'predictive mean at x = 0', value: formatNumber(ppd.mean[60]) },
        { label: '90% interval width at x = 0', value: formatNumber(ppd.upper[60] - ppd.lower[60]) },
        { label: '90% interval width at x = 3', value: formatNumber(ppd.upper[mid] - ppd.lower[mid]) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 300} narrowAspect={1.2} build={buildPrior} />
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 300}
          narrowAspect={1.2}
          build={buildPredict}
          overlay={
            <DraggablePoints
              points={context}
              constrain={inBox(PFN_RANGE, Y_RANGE)}
              onChange={(pts) => setContext(pts.map((p) => [p[0], p[1]] as Point))}
              colour={t.tab6}
              labels={context.map((_, k) => `context point ${k + 1}`)}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
