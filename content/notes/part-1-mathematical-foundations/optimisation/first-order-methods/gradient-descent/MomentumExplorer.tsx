import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, type Range, unionRange } from 'omai-render/figure'
import { DraggablePoints, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { descend, excess, inGrid } from './optim'
import { logisticSurface, type Vec } from './surfaces'

/** First step at which the excess loss falls below `tol`, or undefined if it never does. */
function stepsTo(excessLoss: number[], tol: number): number | undefined {
  const i = excessLoss.findIndex((e) => e < tol)
  return i === -1 ? undefined : i
}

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

export function MomentumExplorer() {
  const tokens = useTokens()
  // The data, the loss surface and the optimum are fixed: computed once, on the engine.
  const surface = useMemo(() => logisticSurface(), [])
  const { values: state, set } = useParams({ logLr: -1, beta: 0.9, steps: 200 })
  const [start, setStart] = useState<Vec>([4, 0])

  const lr = 10 ** state.logLr
  const runs = useMemo(
    () => ({
      plain: descend(surface.f, start, lr, state.steps),
      heavy: descend(surface.f, start, lr, state.steps, state.beta),
    }),
    [surface, start, lr, state.steps, state.beta],
  )

  const loss = useMemo(
    () => heatmap(surface.z, { x: surface.w, y: surface.b, ramp: palette.sequential, label: 'log₁₀ cross-entropy' }),
    [surface],
  )
  const buildSurface = useCallback(
    (fig: Figure) => {
      const path = (name: string, p: Vec[], colour: string) => ({
        name,
        x: p.map((q) => q[0]),
        y: p.map((q) => q[1]),
        colour,
      })
      return cartesian(
        [
          loss,
          lines([path('plain', runs.plain.path, tokens.tab1), path('momentum', runs.heavy.path, tokens.tab2)]),
          points([{ name: 'minimum', x: [surface.optimum[0]], y: [surface.optimum[1]], colour: tokens.fg }]),
        ],
        {
          figure: fig,
          x: { label: 'w', limits: [surface.w[0], surface.w[surface.w.length - 1]] },
          y: { label: 'b', limits: [surface.b[0], surface.b[surface.b.length - 1]] },
        },
      )
    },
    [loss, runs, surface, tokens],
  )

  const curves = useMemo(
    () => ({
      plain: excess(runs.plain.losses, surface.optimumLoss),
      heavy: excess(runs.heavy.losses, surface.optimumLoss),
    }),
    [runs, surface],
  )
  const xRange = useHeld([0, Math.max(1, curves.plain.length - 1, curves.heavy.length - 1)])
  const yRange = useHeld(decades([...curves.plain, ...curves.heavy]))
  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'plain', x: curves.plain.map((_, i) => i), y: curves.plain, colour: tokens.tab1 },
            {
              name: `momentum β = ${formatNumber(state.beta)}`,
              x: curves.heavy.map((_, i) => i),
              y: curves.heavy,
              colour: tokens.tab2,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'step', limits: xRange },
          y: { label: 'L − L*', scale: 'log', limits: yRange },
        },
      ),
    [curves, state.beta, xRange, yRange, tokens],
  )

  const fmtSteps = (n: number | undefined) => (n === undefined ? `> ${state.steps}` : String(n))

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Momentum in a narrow valley"
      caption="Left: $\log_{10}$ cross-entropy of a one-dimensional logistic regression over weight $w$ and bias $b$. The feature is not centred, so the valley is long and thin. Both optimisers use the same step size and start; drag the dot to move the start. Plain gradient descent reaches the valley floor quickly, then crawls along it. Momentum keeps its speed along the floor. With $\beta$ near 1 it overshoots, and its loss rises and falls."
      controls={
        <>
          <NumberField
            label="step size η"
            value={lr}
            onChange={(v) => set({ logLr: Math.round(Math.log10(v) * 100) / 100 })}
            min={10 ** -2.5}
            max={1}
            log
          />
          <NumberField
            label="momentum β"
            value={state.beta}
            onChange={(beta) => set({ beta })}
            min={0}
            max={0.99}
            step={0.01}
          />
          <NumberField
            label="steps"
            value={state.steps}
            onChange={(steps) => set({ steps })}
            min={10}
            max={400}
            step={5}
            integer
          />
        </>
      }
      readouts={[
        { label: 'plain excess loss', value: runs.plain.diverged ? '∞' : formatNumber(curves.plain.at(-1) ?? NaN) },
        { label: 'momentum excess loss', value: runs.heavy.diverged ? '∞' : formatNumber(curves.heavy.at(-1) ?? NaN) },
        { label: 'steps to 10⁻², plain', value: fmtSteps(stepsTo(curves.plain, 1e-2)) },
        { label: 'steps to 10⁻², momentum', value: fmtSteps(stepsTo(curves.heavy, 1e-2)) },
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
              colour={tokens.tab0}
              labels={['start']}
            />
          }
        />
        <ResponsiveChart aspect={1.05} build={buildLoss} />
      </div>
    </FigureFrame>
  )
}
