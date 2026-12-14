import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens, Choice } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { SHAP_FEATURES, type ShapInput, type ShapResult } from '../_shared/tree-shap'

const METHODS = ['path-dependent (tree SHAP)', 'interventional']
type Method = 'path' | 'interventional'
const METHOD_OPTIONS: { value: Method; label: string }[] = [
  { value: 'path', label: METHODS[0] },
  { value: 'interventional', label: METHODS[1] },
]
const SHORT = ['$x_1$', '$x_2$', '$x_3$']
const featureTick = (v: number) => SHORT[Math.round(v)] ?? ''

/**
 * A random forest on three features, of which x₂ is a correlated proxy of x₁ that the target never uses: SHAP
 * dependence plots on the left, mean |SHAP| per feature for path-dependent and interventional values on the right.
 */
export function TreeShapProxy() {
  const t = useTokens()
  const { values, set } = useParams({
    rho: 0.9,
    maxFeatures: 1,
    n: 600,
    trees: 50,
    method: 'path' as Method,
    seed: 1,
  })
  const { rho, maxFeatures, n, trees, method, seed } = values
  const input = useMemo(
    (): ShapInput => ({ rho, maxFeatures, n, trees, explained: 150, background: 80, seed }),
    [rho, maxFeatures, n, trees, seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, ShapResult>({
        name: 'fitting the forest and its SHAP values',
        module: 'trees-and-ensembles/_shared/tree-shap',
        fn: 'study',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<ShapResult>({ stages, inputs: [input] })
  const [last, setLast] = useState<ShapResult | undefined>(undefined)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && finished !== last) setLast(finished)
  const run = finished ?? last
  const featureColours = useMemo(() => [t.tab0, t.tab1, t.tab2], [t])
  const methodColours = useMemo(() => [t.tab3, t.tab4], [t])

  const buildDependence = useCallback(
    (fig: Figure) => {
      const m = method === 'path' ? 0 : 1
      const axes = {
        figure: fig,
        x: { label: 'feature value $x_j$', limits: [-3, 3] as [number, number] },
        y: { label: `SHAP value $\\phi_j$, ${METHODS[m]}` },
      }
      if (run === undefined || run.x.length === 0) return cartesian([], axes)
      return cartesian(
        [
          points(
            [0, 1, 2].map((j) => ({
              name: SHAP_FEATURES[j],
              x: run.x.map((r) => r[j]),
              y: run.phi[m].map((r) => r[j]),
              colour: featureColours[j],
              size: 3,
            })),
          ),
        ],
        axes,
      )
    },
    [run, method, featureColours],
  )

  const buildImportance = useCallback(
    (fig: Figure) => {
      const axes = {
        figure: fig,
        x: { label: '', limits: [-0.5, 2.5] as [number, number], format: featureTick, ticks: { interval: 1 } },
        y: { label: 'mean $|\\phi_j|$' },
      }
      if (run === undefined) return cartesian([], axes)
      return cartesian(
        run.meanAbs.map((m, k) => {
          const xs = [0, 1, 2].map((j) => j + (k - 0.5) * 0.32)
          return histogram(xs, {
            bins: xs.flatMap((x) => [x - 0.14, x + 0.14]),
            weights: m,
            name: METHODS[k],
            colour: methodColours[k],
            opacity: 0.85,
          })
        }),
        axes,
      )
    },
    [run, methodColours],
  )

  const status = job.phase === 'running' ? ` (computing… ${Math.round(100 * job.progress)}%)` : ''
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="SHAP values of a forest that uses a proxy"
      caption={`The target is $y = 2 \\max(0, x_1) + x_3$ + noise, so $x_2$ never enters it; $x_2$ has correlation $\\rho = ${rho}$ with $x_1$. A random forest of ${trees} trees (omai's randomForestRegressor) is fitted to ${n} rows, trying ${maxFeatures} of the 3 features at each split. Left: SHAP dependence plots for 150 training rows, each feature's SHAP value (of the chosen kind) against its own value ($x_1$ blue, $x_2$ orange, $x_3$ green). Right: the mean absolute SHAP value of each feature, path-dependent (amber; omai's ensembleTreeShap) and interventional (pink; exact Shapley values against 80 background rows). With all three features tried at each split, the trees split on $x_1$ and $x_2$ gets almost no credit. Trying one feature at a time forces some splits onto $x_2$, and because the trees use it, both kinds of SHAP value credit it: SHAP explains the model, not the data-generating process.${status}`}
      controls={
        <>
          <NumberField
            label="correlation $\rho$ of $x_2$ with $x_1$"
            value={rho}
            onChange={(v) => set({ rho: v })}
            min={0}
            max={0.99}
            step={0.01}
            ladder={[0, 0.5, 0.9, 0.99]}
          />
          <NumberField
            label="features tried per split"
            value={maxFeatures}
            onChange={(v) => set({ maxFeatures: v })}
            min={1}
            max={3}
            step={1}
            integer
          />
          <NumberField
            label="trees"
            value={trees}
            onChange={(v) => set({ trees: v })}
            min={1}
            max={200}
            step={1}
            integer
            ladder={[1, 10, 50, 200]}
          />
          <NumberField
            label="training rows $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={300}
            max={2000}
            step={1}
            integer
            ladder={[300, 600, 2000]}
          />
          <Choice
            label="dependence plot"
            value={method}
            onChange={(v) => set({ method: v })}
            options={METHOD_OPTIONS}
            width="auto"
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} step={1} integer />
        </>
      }
      readouts={[
        ...SHORT.map((name, j) => ({
          label: `share of splits on ${name}`,
          value: run ? formatNumber(run.splitShare[j]) : '…',
        })),
        ...METHODS.map((name, k) => ({
          label: `${name}: base value $v(\\emptyset)$`,
          value: run ? formatNumber(run.base[k]) : '…',
        })),
        ...METHODS.map((name, k) => ({
          label: `${name}: largest $|\\sum \\phi - (f - v(\\emptyset))|$`,
          value: run ? run.efficiencyGap[k].toExponential(1) : '…',
        })),
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <div className="md:col-span-2">
          <ResponsiveChart aspect={3 / 2} build={buildDependence} />
        </div>
        <ResponsiveChart aspect={3 / 4} build={buildImportance} />
      </div>
    </FigureFrame>
  )
}
