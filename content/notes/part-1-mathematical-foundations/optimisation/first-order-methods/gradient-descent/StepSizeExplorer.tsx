import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { Button } from '@/components/ui/button'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, type Range, unionRange } from 'omai-render/figure'
import { DraggablePoints, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { descend, excess, inGrid } from './optim'
import { curvature, regressionSurface, type Vec } from './surfaces'

const log10 = Math.log10
/** Round log₁₀ η to the field's step of 0.01. */
const roundLog = (v: number) => Math.round(v * 100) / 100

/** A range that covers every range shown so far and never shrinks, so the axes hold still while the controls move. */
function useHeld(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

/** The whole decades around the positive values, for a log axis. */
function decades(values: readonly number[]): Range {
  const [lo, hi] = extentOf(values.filter((v) => v > 0)) ?? [0.1, 1]
  return [10 ** Math.floor(Math.log10(lo)), 10 ** Math.ceil(Math.log10(hi))]
}

export function StepSizeExplorer() {
  const tokens = useTokens()
  // The data, the loss surface, the optimum and the Hessian are fixed: computed once, on the engine.
  const problem = useMemo(() => {
    const surface = regressionSurface()
    return { surface, ...curvature(surface) }
  }, [])
  const { values: state, set } = useParams({ logLr: -1.3, steps: 30 })
  const [start, setStart] = useState<Vec>([-1, 3])

  const lr = 10 ** state.logLr
  const run = useMemo(() => descend(problem.surface.f, start, lr, state.steps), [problem, start, lr, state.steps])

  const { surface } = problem
  const loss = useMemo(
    () => heatmap(surface.z, { x: surface.w, y: surface.b, ramp: palette.sequential, label: '$\\log_{10}$ MSE' }),
    [surface],
  )
  const buildSurface = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          loss,
          lines([
            {
              name: 'path',
              x: run.path.map((p) => p[0]),
              y: run.path.map((p) => p[1]),
              colour: tokens.tab0,
              markers: true,
            },
          ]),
          points([{ name: 'minimum', x: [surface.optimum[0]], y: [surface.optimum[1]], colour: tokens.fg }]),
        ],
        {
          figure: fig,
          x: { label: '$w$', limits: [surface.w[0], surface.w[surface.w.length - 1]] },
          y: { label: '$b$', limits: [surface.b[0], surface.b[surface.b.length - 1]] },
        },
      ),
    [loss, run, surface, tokens],
  )

  const curve = useMemo(() => excess(run.losses, surface.optimumLoss), [run, surface])
  const xRange = useHeld([0, Math.max(1, curve.length - 1)])
  const yRange = useHeld(decades(curve))
  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'MSE − MSE*', x: curve.map((_, i) => i), y: curve, colour: tokens.tab1 }])], {
        figure: fig,
        x: { label: 'step', limits: xRange },
        y: { label: 'MSE − MSE*', scale: 'log', limits: yRange },
      }),
    [curve, xRange, yRange, tokens],
  )

  const limit = 2 / problem.lambdaMax
  const ratio = lr / limit
  const regime =
    run.diverged || ratio >= 1 ? 'diverges' : lr * problem.lambdaMax > 1 ? 'overshoots, converges' : 'no overshoot'
  const preset = (fraction: number) => set({ logLr: roundLog(log10(fraction * limit)) })

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Step size on a quadratic loss"
      caption="Left: $\log_{10}$ MSE of a line fit over slope $w$ and intercept $b$, with the gradient-descent path from the start point. Drag the dot to move the start. Right: the excess loss per step on a log scale, so a straight line means a constant rate. Try the presets, then push $\eta$ past $2/\lambda_{\max}$."
      controls={
        <>
          <NumberField
            label="step size $\eta$"
            value={lr}
            onChange={(v) => set({ logLr: roundLog(log10(v)) })}
            min={10 ** -3}
            max={10 ** -0.7}
            log
          />
          <NumberField
            label="steps"
            value={state.steps}
            onChange={(steps) => set({ steps })}
            min={5}
            max={100}
            step={1}
            integer
          />
          <div className="flex flex-wrap gap-2">
            <Button variant="outline" size="sm" onClick={() => preset(0.1)}>
              Too small
            </Button>
            <Button
              variant="outline"
              size="sm"
              onClick={() => set({ logLr: roundLog(log10(2 / (problem.lambdaMin + problem.lambdaMax))) })}
            >
              Best fixed
            </Button>
            <Button variant="outline" size="sm" onClick={() => preset(0.9)}>
              Zig-zag
            </Button>
            <Button variant="outline" size="sm" onClick={() => preset(1.1)}>
              Diverge
            </Button>
          </div>
        </>
      }
      readouts={[
        { label: '$\\eta$', value: formatNumber(lr) },
        { label: '$\\eta / (2/\\lambda_{\\max})$', value: formatNumber(ratio) },
        {
          label: '$\\kappa = \\lambda_{\\max}/\\lambda_{\\min}$',
          value: formatNumber(problem.lambdaMax / problem.lambdaMin),
        },
        { label: 'regime', value: regime },
        {
          label: 'final excess loss',
          value: run.diverged ? '∞' : formatNumber((run.losses.at(-1) ?? NaN) - surface.optimumLoss),
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          aspect={1.05}
          build={buildSurface}
          overlay={
            <DraggablePoints
              points={[start]}
              onChange={(pts) => {
                const p = pts[0]
                if (p) setStart([inGrid(p[0], surface.w), inGrid(p[1], surface.b)])
              }}
              colour={tokens.tab2}
              labels={['start']}
            />
          }
        />
        <ResponsiveChart aspect={1.05} build={buildLoss} />
      </div>
    </FigureFrame>
  )
}
