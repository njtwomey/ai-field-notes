import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import type { KanEdge, KanInput, KanRun } from './kan.stage'

/** The value once it has stopped changing for `ms` milliseconds, so training follows a field when it settles. */
function useSettled<T>(value: T, ms = 250): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/** The last finished result, kept on screen while the next run trains. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

const SYMBOL_NAMES: Record<string, string> = { 'x^2': 'x²', 'x^3': 'x³', 'x^4': 'x⁴', gaussian: 'exp(−x²)' }
const symbol = (e: KanEdge | undefined): string =>
  e === undefined || e.symbol === '' ? '…' : `${SYMBOL_NAMES[e.symbol] ?? e.symbol} (R² = ${formatNumber(e.r2)})`

/**
 * A Kolmogorov-Arnold network [2, h, 1] fitted to exp(sin(πx₁) + x₂²): every learned edge function, grouped by the
 * input it reads, and the training error beside a multilayer perceptron with about as many parameters.
 */
export function KanEdges() {
  const tk = useTokens()
  const { values, set } = useParams({ hidden: 5, grid: 5, steps: 100, points: 200, seed: 0 })
  const latest = useMemo<KanInput>(() => ({ ...values }), [values])
  const settled = useSettled(latest)
  const stages = useMemo(
    () => [
      contentStage<undefined, KanRun>({
        name: 'training',
        module: 'kolmogorov-arnold-network/kan',
        fn: 'kanRun',
        input: () => settled,
      }),
    ],
    [settled],
  )
  const job = useJob<KanRun>({ stages, inputs: [settled] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = run === undefined || JSON.stringify(run.input) !== JSON.stringify(latest)
  const fade = stale ? 0.4 : 1

  const groups = useMemo(() => {
    const edges = run?.edges ?? []
    const pick = (layer: number, i?: number) => edges.filter((e) => e.layer === layer && (i === undefined || e.i === i))
    const strongest = (list: KanEdge[]) =>
      list.reduce<KanEdge | undefined>((a, e) => (a && a.scale >= e.scale ? a : e), undefined)
    const first = pick(0)
    const top = Math.max(1e-9, ...first.map((e) => e.scale))
    const second = pick(1)
    const top2 = Math.max(1e-9, ...second.map((e) => e.scale))
    return {
      x1: pick(0, 0),
      x2: pick(0, 1),
      out: second,
      top,
      top2,
      best: [strongest(pick(0, 0)), strongest(pick(0, 1)), strongest(second)],
    }
  }, [run])

  const edgeChart = useCallback(
    (list: KanEdge[], top: number, colour: string, xLabel: string, yLabel: string) => (fig: Figure) => {
      const series = list.map((e) => ({
        name: `edge to node ${e.layer === 0 ? e.j + 1 : 'out'}${e.layer === 1 ? ` from node ${e.i + 1}` : ''}`,
        x: e.x,
        y: e.y,
        colour,
        width: 2,
        opacity: fade * (0.15 + (0.85 * e.scale) / top),
      }))
      return cartesian([lines(series.length > 0 ? series : [{ name: 'training', x: [], y: [], colour: tk.muted }])], {
        figure: fig,
        x: { label: xLabel },
        y: { label: yLabel },
      })
    },
    [fade, tk],
  )
  const buildX1 = useMemo(
    () => edgeChart(groups.x1, groups.top, tk.tab0, 'input x₁', 'φ(x₁) on each edge'),
    [edgeChart, groups, tk],
  )
  const buildX2 = useMemo(
    () => edgeChart(groups.x2, groups.top, tk.tab1, 'input x₂', 'φ(x₂) on each edge'),
    [edgeChart, groups, tk],
  )
  const buildOut = useMemo(
    () => edgeChart(groups.out, groups.top2, tk.tab2, 'hidden node value', 'φ on each edge to the output'),
    [edgeChart, groups, tk],
  )
  const buildLoss = useCallback(
    (fig: Figure) => {
      const curve = (losses: number[]) => ({
        x: losses.map((_, k) => k + 1),
        y: losses.map((v) => Math.sqrt(Math.max(v, 1e-12))),
      })
      return cartesian(
        [
          lines(
            run
              ? [
                  { name: 'KAN', ...curve(run.kan.losses), colour: tk.fg, width: 2, opacity: fade },
                  {
                    name: `MLP [2, ${run.mlp.width}, ${run.mlp.width}, 1]`,
                    ...curve(run.mlp.losses),
                    colour: tk.tab3,
                    width: 2,
                    opacity: fade,
                  },
                ]
              : [{ name: 'training', x: [], y: [], colour: tk.muted }],
          ),
        ],
        {
          figure: fig,
          x: { label: 'L-BFGS iteration' },
          y: { label: 'training RMSE', scale: 'log', limits: [0.003, 10] },
        },
      )
    },
    [run, fade, tk],
  )

  const training = job.phase === 'running' ? `training… ${Math.round(100 * job.progress)}%` : undefined

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The learned edges of a Kolmogorov-Arnold network"
      caption="A KAN with widths [2, h, 1] and cubic B-spline edges on a grid of G intervals, fitted by L-BFGS to f(x₁, x₂) = exp(sin(πx₁) + x₂²) on points drawn uniformly from [−1, 1]². Top: the h edge functions that read x₁ (left) and x₂ (right). Bottom left: the h edge functions from the hidden nodes to the output; each is drawn over the range its hidden node takes on the data. Faint curves are edges of small average magnitude, which pruning would remove. Bottom right: the training error of the KAN against a tanh perceptron with about as many parameters. A finer grid fits the training points more closely and, with few points, generalises worse."
      controls={
        <>
          <NumberField
            label="hidden nodes h"
            value={values.hidden}
            onChange={(v) => set({ hidden: v })}
            min={1}
            max={8}
            step={1}
            integer
          />
          <NumberField
            label="grid intervals G"
            value={values.grid}
            onChange={(v) => set({ grid: v })}
            min={2}
            max={30}
            step={1}
            integer
            ladder={[3, 5, 10, 20]}
          />
          <NumberField
            label="L-BFGS iterations"
            value={values.steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={300}
            step={10}
            integer
            ladder={[50, 100, 200]}
            slider={false}
          />
          <NumberField
            label="training points"
            value={values.points}
            onChange={(v) => set({ points: v })}
            min={50}
            max={400}
            step={10}
            integer
            ladder={[100, 200, 400]}
            slider={false}
          />
          <NumberField
            label="seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={99}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'KAN parameters', value: training ?? (run ? `${run.kan.parameters}` : '…') },
        {
          label: 'KAN RMSE train / test',
          value: run ? `${formatNumber(run.kan.train)} / ${formatNumber(run.kan.test)}` : '…',
        },
        { label: 'MLP parameters', value: run ? `${run.mlp.parameters}` : '…' },
        {
          label: 'MLP RMSE train / test',
          value: run ? `${formatNumber(run.mlp.train)} / ${formatNumber(run.mlp.test)}` : '…',
        },
        { label: 'strongest x₁ edge looks like', value: symbol(groups.best[0]) },
        { label: 'strongest x₂ edge looks like', value: symbol(groups.best[1]) },
        { label: 'strongest output edge looks like', value: symbol(groups.best[2]) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 260} build={buildX1} />
        <ResponsiveChart className="min-w-0" aspect={360 / 260} build={buildX2} />
        <ResponsiveChart className="min-w-0" aspect={360 / 260} build={buildOut} />
        <ResponsiveChart className="min-w-0" aspect={360 / 260} build={buildLoss} />
      </div>
    </FigureFrame>
  )
}
