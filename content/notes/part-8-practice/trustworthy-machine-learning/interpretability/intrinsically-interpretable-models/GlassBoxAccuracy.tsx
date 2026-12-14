import { useCallback, useMemo, useState } from 'react'
import { cartesian, type Curve, type Layer, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { GlassBoxStudy, SmallTree, SparseModel } from '../_shared/glass-box-study'
import type { GlassBoxInput } from './glass-box.stage'

const fmt = (v: number | undefined, digits = 3) =>
  v !== undefined && Number.isFinite(v) ? formatNumber(v, { digits }) : '—'

/** Keep the last finished result on screen while the next one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(undefined)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** The sparse model as an equation: the log-odds of a benign mass from standardised features. */
function equation(m: SparseModel): string {
  const terms = m.terms.map((t) => `${t.coef < 0 ? '−' : '+'} ${Math.abs(t.coef).toFixed(2)} × ${t.feature}`)
  return `log-odds(benign) = ${m.intercept.toFixed(2)} ${terms.join(' ')}`
}

/**
 * Accuracy against size for two glass-box model classes on the breast cancer data: sparse L1 logistic regressions by
 * their number of nonzero coefficients and CART trees by their number of leaves, with a random forest and gradient
 * boosting as black-box references; the readouts show the models within the chosen size budget.
 */
export function GlassBoxAccuracy() {
  const t = useTokens()
  const { values, set } = useParams({ budget: 7, seed: 1, forestTrees: 100 })
  const { budget, seed, forestTrees } = values

  const stages = useMemo(() => {
    const input: GlassBoxInput = { seed, forestTrees }
    return [
      contentStage<undefined, GlassBoxStudy>({
        name: 'fitting sparse models, trees and black boxes',
        module: 'intrinsically-interpretable-models/glass-box',
        fn: 'runGlassBox',
        input: () => input,
      }),
    ]
  }, [seed, forestTrees])
  const job = useJob<GlassBoxStudy>({ stages, inputs: [seed, forestTrees] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const path = useMemo(() => (result ? result.path : []), [result])
  const trees = useMemo(() => (result ? result.trees : []), [result])
  const sparse: SparseModel | undefined = path.filter((m) => m.nonzero <= budget).at(-1)
  const tree: SmallTree | undefined = trees.filter((m) => m.leaves <= budget).at(-1)
  const xMax = 20

  const build = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (result) {
        const refs: Curve[] = [
          {
            name: `random forest (${forestTrees} trees)`,
            x: [0, xMax],
            y: [result.forest, result.forest],
            colour: t.fg,
            dash: 'dashed',
          },
          {
            name: 'gradient boosting (100 stages)',
            x: [0, xMax],
            y: [result.boosting, result.boosting],
            colour: t.muted,
            dash: 'dotted',
          },
        ]
        layers.push(
          lines([
            {
              name: 'sparse logistic regression',
              x: path.map((m) => m.nonzero),
              y: path.map((m) => m.accuracy),
              colour: t.tab0,
              width: 2,
            },
            {
              name: 'decision tree',
              x: trees.map((m) => m.leaves),
              y: trees.map((m) => m.accuracy),
              colour: t.tab1,
              width: 2,
            },
            ...refs,
          ]),
          points([
            {
              name: 'penalties on the path',
              x: path.map((m) => m.nonzero),
              y: path.map((m) => m.accuracy),
              colour: t.tab0,
              size: 6,
            },
            {
              name: 'tree sizes',
              x: trees.map((m) => m.leaves),
              y: trees.map((m) => m.accuracy),
              colour: t.tab1,
              size: 6,
            },
          ]),
        )
        const chosen = [
          ...(sparse ? [{ x: sparse.nonzero, y: sparse.accuracy }] : []),
          ...(tree ? [{ x: tree.leaves, y: tree.accuracy }] : []),
        ]
        if (chosen.length > 0)
          layers.push(
            points([
              {
                name: 'models within the budget',
                x: chosen.map((c) => c.x),
                y: chosen.map((c) => c.y),
                colour: t.fg,
                symbol: 'diamond',
                size: 10,
              },
            ]),
          )
      }
      const low = Math.min(0.85, ...path.map((m) => m.accuracy), ...trees.map((m) => m.accuracy))
      return cartesian(layers, {
        figure: fig,
        x: { label: 'model size (nonzero coefficients, or leaves)', limits: [0, xMax] },
        y: { label: 'accuracy on 189 test masses', limits: [Math.floor(low * 20) / 20, 1] },
      })
    },
    [result, path, trees, sparse, tree, forestTrees, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Small readable models against black boxes"
      caption={`The Wisconsin breast cancer data: 30 features of cell nuclei for 569 breast masses, malignant or benign, split at random into 380 training and 189 test masses. Blue: logistic regressions with an L1 penalty on standardised features, one per penalty on a decreasing path, placed at their number of nonzero coefficients. Orange: CART trees grown to a bounded number of leaves. The dashed ink line is a random forest and the dotted grey line gradient boosting, neither of which can be read. Drag the green vertical line, or type a number, to set a size budget; the ink diamonds and the readouts show the best sparse model and the largest tree within it. A sparse model with five to seven features matches or beats both black boxes, and trees gain little beyond about five leaves. With 189 test masses, one mass is half a point of accuracy, so differences below about two points are noise; change the seed to see another split.${stale ? ` (Fitting: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (Failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <NumberField
            label="size budget"
            value={budget}
            onChange={(v) => set({ budget: v })}
            min={1}
            max={xMax}
            integer
            ladder={[2, 4, 7]}
          />
          <NumberField
            label="trees in the forest"
            value={forestTrees}
            onChange={(v) => set({ forestTrees: v })}
            min={10}
            max={300}
            integer
            ladder={[50, 100, 200]}
          />
          <NumberField
            label="seed of the split"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            integer
          />
        </>
      }
      readouts={[
        {
          label: 'sparse model',
          value: sparse ? `${sparse.nonzero} features, accuracy ${fmt(sparse.accuracy)}` : 'none within the budget',
        },
        {
          label: 'tree',
          value: tree ? `${tree.leaves} leaves, accuracy ${fmt(tree.accuracy)}` : 'none within the budget',
        },
        { label: 'random forest', value: fmt(result?.forest) },
        { label: 'gradient boosting', value: fmt(result?.boosting) },
        { label: 'majority class', value: fmt(result?.majority) },
      ]}
    >
      <div className="flex w-full flex-col gap-3">
        <ResponsiveChart
          aspect={720 / 300}
          narrowAspect={1.3}
          build={build}
          overlay={
            result ? (
              <DraggableLine
                colour={t.tab2}
                axis="x"
                value={budget}
                onChange={(x) => set({ budget: Math.min(xMax, Math.max(1, Math.round(x))) })}
                min={1}
                max={xMax}
                step={1}
                label="budget"
              />
            ) : undefined
          }
        />
        <div className="grid gap-3 text-xs md:grid-cols-2">
          <div>
            <div className="mb-1 text-muted-foreground">sparse model (coefficients per standard deviation)</div>
            <div>{sparse ? equation(sparse) : '—'}</div>
          </div>
          <div>
            <div className="mb-1 text-muted-foreground">tree (thresholds in the features' units)</div>
            <pre className="h-40 overflow-auto rounded border p-2 text-[11px] leading-snug">
              {tree ? tree.text : '—'}
            </pre>
          </div>
        </div>
      </div>
    </FigureFrame>
  )
}
