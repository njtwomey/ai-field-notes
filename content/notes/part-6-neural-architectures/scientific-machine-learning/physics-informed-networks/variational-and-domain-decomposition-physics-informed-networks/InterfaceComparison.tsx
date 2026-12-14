import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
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
import { contentStage } from '@/workers/stage'
import { decades, panel } from '../_shared/figure-helpers'
import {
  interfaceFem,
  interfaceProblem,
  variationalMethods,
  type VariationalMethod,
  type VariationalOptions,
  type VariationalRun,
} from '../_shared/variational'

const PANEL = 240
const FLOOR = 1e-7
const GRID = Array.from({ length: 201 }, (_, i) => i / 200)
const LABEL: Record<VariationalMethod, string> = {
  strong: 'strong form',
  ritz: 'deep Ritz',
  weak: 'weak form',
  decomposed: 'two subdomains',
}

/**
 * −(k u′)′ = 1 on [0, 1] with zero ends and k jumping from 1 to k₂ at s, solved by four networks trained from the same
 * weights in the stage worker: the strong-form residual, the Ritz energy, the weak form against sine test functions, and
 * one network per material joined by interface penalties. The exact solution and a linear finite-element solution are
 * drawn for reference.
 */
export function InterfaceComparison() {
  const { values, set } = useParams({
    contrast: 10,
    s: 0.5,
    tests: 16,
    adamSteps: 500,
    rate: 0.01,
    lbfgsSteps: 200,
    elements: 8,
    seed: 0,
  })
  const { contrast, s, tests, adamSteps, rate, lbfgsSteps, elements, seed } = values
  const t = useTokens()
  const colour = useMemo<Record<VariationalMethod, string>>(
    () => ({ strong: t.tab7, ritz: t.tab0, weak: t.tab2, decomposed: t.tab6 }),
    [t],
  )

  const input = useMemo<VariationalOptions>(
    () => ({ k1: 1, k2: contrast, s, tests, adamSteps, learningRate: rate, lbfgsSteps, seed }),
    [contrast, s, tests, adamSteps, rate, lbfgsSteps, seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, VariationalRun[]>({
        name: 'training',
        module: 'physics-informed-networks/_shared/variational',
        fn: 'variationalRuns',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<VariationalRun[]>({ stages, inputs: [input] })
  const [last, setLast] = useState<{ input: VariationalOptions; runs: VariationalRun[] } | null>(null)
  const finished = job.phase === 'done' ? job.result : undefined
  if (finished !== undefined && (last === null || last.runs !== finished)) setLast({ input, runs: finished })
  const shown = useMemo(() => (finished !== undefined ? { input, runs: finished } : last), [finished, input, last])
  const runs = useMemo(() => shown?.runs ?? [], [shown])
  const stale = finished === undefined && last !== null

  // The exact solution follows the controls at once; the networks' errors are measured against their own problem.
  const exact = useMemo(() => {
    const p = interfaceProblem(1, contrast, s)
    return { u: GRID.map(p.solution), flux: GRID.map(p.flux), limit: GRID.map(p.smoothLimit) }
  }, [contrast, s])
  const fem = useMemo(() => interfaceFem(1, contrast, s, elements), [contrast, s, elements])
  const pointwise = useMemo(() => {
    if (!shown) return []
    const p = interfaceProblem(1, shown.input.k2 ?? 10, shown.input.s ?? 0.5)
    return shown.runs.map((r) => r.u.map((v, i) => Math.max(FLOOR, Math.abs(v - p.solution(r.xs[i])))))
  }, [shown])

  const handle = (
    <DraggableLine
      colour={t.tab1}
      axis="x"
      value={s}
      onChange={(v) => set({ s: Math.round(Math.min(0.8, Math.max(0.2, v)) * 100) / 100 })}
      min={0.2}
      max={0.8}
      step={0.01}
      label="interface $s$"
    />
  )

  const solutionChart = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'strong-form limit', x: GRID, y: exact.limit, colour: t.tab7, dash: 'dotted' },
            ...runs.map((r) => ({ name: LABEL[r.method], x: r.xs, y: r.u, colour: colour[r.method] })),
            { name: 'exact', x: GRID, y: exact.u, colour: t.fg, dash: 'dashed', width: 2 },
          ]),
          points([{ name: 'finite elements', x: fem.nodes, y: fem.u, colour: t.fg, symbol: 'diamond', size: 7 }]),
        ],
        { figure: fig, title: 'solution $u(x)$', x: { label: '$x$', limits: [0, 1] }, y: { label: '$u$' } },
      ),
    [exact, fem, runs, colour, t],
  )
  const fluxChart = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...runs.map((r) => ({ name: LABEL[r.method], x: r.xs, y: r.flux, colour: colour[r.method] })),
            { name: 'exact', x: GRID, y: exact.flux, colour: t.fg, dash: 'dashed', width: 2 },
          ]),
        ],
        { figure: fig, title: "flux $k u'(x)$", x: { label: '$x$', limits: [0, 1] }, y: { label: "$k u'$" } },
      ),
    [exact, runs, colour, t],
  )
  const total = Math.max(10, adamSteps + lbfgsSteps)
  const historyChart = useCallback(
    (fig: Figure) =>
      cartesian(
        runs.length
          ? [
              lines(
                runs.map((r) => ({
                  name: LABEL[r.method],
                  x: r.steps,
                  y: r.error.map((e) => Math.max(FLOOR, e)),
                  colour: colour[r.method],
                })),
              ),
            ]
          : [],
        {
          figure: fig,
          title: 'relative $L_2$ error during training',
          x: { label: 'step', limits: [0, total] },
          y: {
            label: 'error',
            scale: 'log',
            limits: decades(
              runs.flatMap((r) => r.error),
              [1e-4, 1],
            ),
          },
        },
      ),
    [runs, colour, total],
  )
  const errorChart = useCallback(
    (fig: Figure) =>
      cartesian(
        runs.length
          ? [
              lines(
                runs.map((r, i) => ({
                  name: LABEL[r.method],
                  x: r.xs,
                  y: pointwise[i] ?? [],
                  colour: colour[r.method],
                })),
              ),
            ]
          : [],
        {
          figure: fig,
          title: 'pointwise error $|u_\\theta - u|$',
          x: { label: '$x$', limits: [0, 1] },
          y: { label: 'error', scale: 'log', limits: decades(pointwise.flat(), [FLOOR, 1]) },
        },
      ),
    [runs, pointwise, colour],
  )

  const percent = (e?: number) => (e === undefined || !Number.isFinite(e) ? '…' : `${(100 * e).toFixed(2)}%`)
  const errorOf = (method: VariationalMethod) => runs.find((r) => r.method === method)?.error.at(-1)
  const status =
    job.phase === 'running' ? `training ${Math.round(100 * job.progress)}%` : job.phase === 'error' ? 'failed' : 'done'

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Strong, energy, weak and decomposed losses at a material interface"
      caption={`The diffusion equation $-(k u')' = 1$ on $[0, 1]$ with $u(0) = u(1) = 0$, where $k$ is 1 left of the interface $s$ and $k_2$ right of it. The exact solution (dashed ink) has a kink at $s$: the flux $k u'$ is continuous there and the slope $u'$ is not. Four networks with two hidden layers of 16 tanh units start from the same weights, with the end values built in, and train for the same Adam and L-BFGS steps. The strong-form network (red) fits $k u'' + 1 = 0$ at Gauss points on both sides; being smooth, it keeps $u'$ continuous and converges towards the dotted curve, which solves the equation with the wrong interface condition. The deep Ritz network (blue) minimises the energy $\\int (\\tfrac{1}{2} k u'^2 - u)\\, dx$ and the weak-form network (green) matches $\\int k u' v'\\, dx = \\int v\\, dx$ for the chosen number of sine test functions $v$; both receive the flux condition from the integral form and round the kink. The decomposed model (purple) uses one network per material, each in strong form, with penalties on the jumps of $u$ and of $k u'$ at $s$. Ink diamonds are linear finite elements with $s$ as a node. Drag the vertical line to move the interface. Top: solution and flux. Bottom: relative $L_2$ error against the step and pointwise error at the end, both on log scales.${stale ? ' The curves shown belong to the previous settings until the new runs finish.' : ''}`}
      controls={
        <div className="flex flex-wrap gap-3">
          <NumberField
            label="contrast $k_2 / k_1$"
            value={contrast}
            onChange={(v) => set({ contrast: v })}
            min={1}
            max={100}
            ladder={[1, 3, 10, 30]}
          />
          <NumberField
            label="test functions"
            value={tests}
            onChange={(v) => set({ tests: v })}
            min={1}
            max={64}
            step={1}
            integer
            ladder={[4, 8, 16, 32]}
          />
          <NumberField
            label="Adam steps"
            value={adamSteps}
            onChange={(v) => set({ adamSteps: v })}
            min={0}
            max={5000}
            step={1}
            integer
            ladder={[200, 500, 1000, 2000]}
          />
          <NumberField
            label="Adam learning rate"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={1e-4}
            max={0.1}
            ladder={[0.003, 0.01, 0.03]}
          />
          <NumberField
            label="L-BFGS steps"
            value={lbfgsSteps}
            onChange={(v) => set({ lbfgsSteps: v })}
            min={0}
            max={2000}
            step={1}
            integer
            ladder={[0, 200, 500]}
          />
          <NumberField
            label="finite elements"
            value={elements}
            onChange={(v) => set({ elements: v })}
            min={2}
            max={64}
            step={1}
            integer
            ladder={[4, 8, 16, 32]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </div>
      }
      readouts={[
        { label: 'status', value: status },
        ...variationalMethods.map((m) => ({ label: `error, ${LABEL[m]}`, value: percent(errorOf(m)) })),
        { label: 'error, finite elements', value: percent(fem.error) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart {...panel(PANEL)} build={solutionChart} overlay={handle} />
        <ResponsiveChart {...panel(PANEL)} build={fluxChart} overlay={handle} />
        <ResponsiveChart {...panel(PANEL)} build={historyChart} />
        <ResponsiveChart {...panel(PANEL)} build={errorChart} overlay={handle} />
      </div>
    </FigureFrame>
  )
}
