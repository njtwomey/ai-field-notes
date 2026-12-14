import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, columns, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  alongAxis,
  chain,
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { adaptiveHalting } from '../_shared/adaptive-halting'

const TOKENS = ['the', 'cat', 'that', 'the', 'dog', 'chased', 'ran', 'away']
const X = TOKENS.map((_, i) => i)
const START = [0.9, 0.35, 0.2, 0.9, 0.35, 0.15, 0.3, 0.6]
const word = (v: number) => TOKENS[Math.round(v)] ?? ''

/** Adaptive computation time on eight positions: each halts when its summed halting probabilities reach 1 − ε. */
export function HaltingSteps() {
  const t = useTokens()
  const { values, set } = useParams({ halting: START, threshold: 0.99, maxSteps: 8 })
  const maxSteps = Math.min(16, Math.max(1, Math.round(values.maxSteps)))
  const epsilon = 1 - values.threshold
  const result = useMemo(
    () =>
      adaptiveHalting(
        values.halting.map((p) => Array.from({ length: maxSteps }, () => p)),
        epsilon,
        maxSteps,
      ),
    [values.halting, epsilon, maxSteps],
  )
  const pb = usePlayback(maxSteps + 1, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [result, pause, seek])
  const step = Math.min(pb.frame, maxSteps)

  // The summed weight of each position after `step` steps, split into the h's before its last step and its remainder.
  const before = result.weights.map((w, i) =>
    w.slice(0, Math.min(step, (result.steps[i] ?? 1) - 1)).reduce((a, b) => a + b, 0),
  )
  const halted = result.steps.map((n) => step >= n)
  const total = before.map((b, i) => (halted[i] ? 1 : b))

  const buildRates = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            {
              name: 'halting probability per step',
              x: X,
              y: values.halting,
              colour: t.tab0,
              size: 9,
            },
          ]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'position', limits: [-0.5, TOKENS.length - 0.5], ticks: { interval: 1 }, format: word },
          y: { label: '$h$ per step', limits: [0, 1] },
        },
      ),
    [values.halting, t],
  )

  const buildSums = useCallback(
    (fig: Figure) => {
      const running = total.map((v, i) => (halted[i] ? 0 : v))
      const done = total.map((v, i) => (halted[i] ? v : 0))
      const remainder = result.remainders.map((r, i) => (halted[i] ? r : 0))
      const doneBase = done.map((v, i) => v - (remainder[i] ?? 0))
      const labelled = X.filter((i) => halted[i])
      const bars = [
        { weights: running, name: 'still pondering: sum of $h$ so far', colour: t.tab0 },
        { weights: done, name: 'halted: remainder $R$ at the last step', colour: t.tab2 },
        { weights: doneBase, name: 'halted: sum of $h$ before the last step', colour: t.tab1 },
      ].filter((b) => b.weights.some((w) => w > 0))
      return cartesian(
        [
          ...bars.map((b) =>
            columns([{ x: X, height: b.weights, width: 0.76, name: b.name, colour: b.colour, opacity: 0.75 }]),
          ),
          ...(labelled.length > 0
            ? [
                points([
                  {
                    name: 'steps taken',
                    x: labelled,
                    y: labelled.map(() => 1.08),
                    labels: labelled.map((i) => `N = ${result.steps[i]}`),
                    symbol: 'none',
                    colour: t.fg,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'position', limits: [-0.5, TOKENS.length - 0.5], ticks: { interval: 1 }, format: word },
          y: { label: 'summed halting weight', limits: [0, 1.2] },
        },
      )
    },
    [total, halted, result, t],
  )

  const meanSteps = result.steps.reduce((a, b) => a + b, 0) / TOKENS.length
  const meanPonder = result.ponder.reduce((a, b) => a + b, 0) / TOKENS.length
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Each position decides how many steps it takes"
      playback={pb}
      purpose="Drag each position's halting probability and the threshold, then play the steps to see where each position stops and what remainder its last step gets."
      caption={`Adaptive computation time on eight positions of a sentence. Top: the probability $h$ that each position's halting unit gives at every step; in a trained universal transformer it is read from the position's state and changes from step to step, here it is fixed per position so the rule is easy to follow. Bottom: after each step, a position adds its $h$ to a running sum. It halts at the first step $N$ where the sum would reach the threshold $1 - \\varepsilon$, or at the limit of ${maxSteps} steps, and that last step gets the remainder $R$, 1 minus the sum of the earlier values of $h$, so its weights sum to 1. A halted position's state is copied unchanged through later steps, and its output is the weighted mean of its states with these weights. Positions with small $h$ ponder longest. The ponder cost $N + R$, averaged over positions and scaled by a time penalty, is added to the loss. Drag the points to change $h$, and the horizontal line to change the threshold $1 - \\varepsilon$. Play to run the steps one at a time.`}
      controls={
        <>
          <NumberField
            label="most steps"
            value={values.maxSteps}
            onChange={(v) => set({ maxSteps: v })}
            min={1}
            max={16}
            step={1}
            integer
            ladder={[4, 8, 12, 16]}
          />
          <div className="w-full">
            <Player controller={pb} stamp={(f) => `step ${Math.min(f, maxSteps)}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'step', value: String(step) },
        { label: 'threshold $1 - \\varepsilon$', value: formatNumber(values.threshold, { digits: 3 }) },
        { label: 'steps per position', value: result.steps.join(', ') },
        { label: 'mean steps', value: formatNumber(meanSteps, { digits: 3 }) },
        { label: 'mean ponder cost $N + R$', value: formatNumber(meanPonder, { digits: 3 }) },
        { label: 'still pondering', value: String(halted.filter((h) => !h).length) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 170}
        narrowAspect={1.8}
        build={buildRates}
        overlay={
          <DraggablePoints
            points={X.map((x, i) => [x, values.halting[i] ?? 0.5] as [number, number])}
            onChange={(ps) => set({ halting: ps.map((p) => p[1]) })}
            constrainEach={(i) => chain(alongAxis('y', i), inBox([i, i], [0.02, 1]))}
            labels={TOKENS.map((w, i) => `halting probability of position ${i + 1}, ${w}`)}
            colour={t.tab0}
          />
        }
      />
      <ResponsiveChart
        className="mt-4"
        aspect={720 / 240}
        narrowAspect={1.4}
        build={buildSums}
        overlay={
          <DraggableLine
            axis="y"
            value={values.threshold}
            onChange={(v) => set({ threshold: Math.min(1, Math.max(0.5, v)) })}
            min={0.5}
            max={1}
            step={0.005}
            label="threshold $1 - \varepsilon$"
            colour={t.tab3}
          />
        }
      />
    </FigureFrame>
  )
}
