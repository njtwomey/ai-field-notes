import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { CELLS, compounding, returnError } from '../_shared/compounding'

const STEPS = 60
const K_AXIS = Array.from({ length: STEPS + 1 }, (_, k) => k)
const CELL_AXIS = Array.from({ length: CELLS }, (_, s) => s)

/**
 * Compounding model error, computed exactly: the total-variation distance between the true and the modelled state
 * distribution k steps ahead, against the bound kε, and the two distributions at a draggable k.
 */
export function CompoundingError() {
  const t = useTokens()
  const { values, set } = useParams({ eps: 0.05, gamma: 0.9, k: 10 })
  const { eps, gamma, k } = values
  const run = useMemo(() => compounding(eps, STEPS), [eps])
  const ret = useMemo(() => returnError(eps, gamma), [eps, gamma])
  const dk = run.d[k] ?? 0

  const buildDistance = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'bound $k\\varepsilon$',
              x: K_AXIS,
              y: K_AXIS.map((i) => Math.min(1, i * eps)),
              colour: t.muted,
              dash: 'dashed',
              width: 1.5,
            },
            { name: 'exact $d_k$', x: K_AXIS, y: run.d, colour: t.tab0, width: 2 },
          ]),
          points([{ name: 'step $k$', x: [k], y: [dk], colour: t.fg, symbol: 'diamond', size: 10 }]),
        ],
        {
          figure: fig,
          title: 'distance between true and imagined state distributions',
          x: { label: 'steps ahead $k$', limits: [0, STEPS] },
          y: { label: 'total variation $d_k$', limits: [0, 1] },
        },
      ),
    [run, eps, k, dk, t],
  )

  const buildDistributions = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(
            CELL_AXIS.map((s) => s - 0.2),
            {
              bins: CELL_AXIS.flatMap((s) => [s - 0.4, s]),
              weights: run.truth[k] ?? [],
              name: 'true chain',
              colour: t.tab0,
            },
          ),
          histogram(
            CELL_AXIS.map((s) => s + 0.2),
            {
              bins: CELL_AXIS.flatMap((s) => [s, s + 0.4]),
              weights: run.model[k] ?? [],
              name: 'model',
              colour: t.tab1,
            },
          ),
        ],
        {
          figure: fig,
          title: `where the robot is after k = ${k} steps`,
          x: { label: 'cell on the circular track', limits: [-0.6, CELLS - 0.4] },
          y: { label: 'probability', limits: [0, 1] },
        },
      ),
    [run, k, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Compounding model error on a circular track"
      caption="A robot moves round a track of 20 cells, starting in cell 0. Each step it advances one cell with probability 0.8 and stays put with probability 0.2. The learned model is right except that, with probability $\varepsilon$, it predicts a step backwards, so each of its one-step predictions is exactly $\varepsilon$ from the truth in total variation. Left: the exact distance $d_k$ between the true and the modelled distribution of the robot's cell $k$ steps ahead, and the bound $k\varepsilon$ of the triangle-inequality argument (dashed). The bound is tight at $k = 1$ and loose later, because the two distributions cannot be further apart than 1. Right: the two distributions at the chosen $k$. Drag the vertical line to choose $k$. The readouts give the error in the discounted return of the reward $\cos(2\pi s/20)$, whose largest size is 1, and the bound $2\gamma\varepsilon/(1 - \gamma)^2$."
      controls={
        <>
          <NumberField
            label="one-step model error $\varepsilon$"
            value={eps}
            onChange={(v) => set({ eps: v })}
            min={0}
            max={0.3}
            step={0.01}
            ladder={[0.01, 0.05, 0.1]}
          />
          <NumberField
            label="discount $\gamma$"
            value={gamma}
            onChange={(v) => set({ gamma: v })}
            min={0.5}
            max={0.99}
            step={0.01}
            ladder={[0.5, 0.9, 0.99]}
          />
        </>
      }
      readouts={[
        { label: 'steps ahead $k$', value: String(k) },
        {
          label: '$d_k$ (exact) / $k\\varepsilon$',
          value: `${formatNumber(dk)} / ${formatNumber(Math.min(1, k * eps))}`,
        },
        { label: 'error in the discounted return', value: formatNumber(ret.error) },
        { label: 'bound $2\\gamma\\varepsilon/(1 - \\gamma)^2$', value: formatNumber(ret.bound) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          aspect={1.3}
          build={buildDistance}
          overlay={
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={k}
              onChange={(x) => set({ k: Math.min(STEPS, Math.max(0, Math.round(x))) })}
              min={0}
              max={STEPS}
              step={1}
              label="steps ahead $k$"
            />
          }
        />
        <ResponsiveChart aspect={1.3} build={buildDistributions} />
      </div>
    </FigureFrame>
  )
}
