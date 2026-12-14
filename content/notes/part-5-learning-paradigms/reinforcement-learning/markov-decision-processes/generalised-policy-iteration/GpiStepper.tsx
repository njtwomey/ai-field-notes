import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, useParams, usePlayback, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { gpiTrace } from '../_shared/gpi'
import { gridAxes, gridLayers } from '../_shared/grid-chart'
import { gridTask } from '../_shared/grid-model'
import { omaiMdp, withTerminalValues } from '../_shared/planning'

/** The gridworld of the value- and policy-iteration figures: walls in column 3, the +1 goal top right, the −1 trap. */
const ROWS = ['......G', '...#...', '...#..T', '...#...', 'S......']
const WIDTH = 7
const HEIGHT = 5
const GOAL = 4 * WIDTH + 6
const TRAP = 2 * WIDTH + 6
const START = 0
const RANGE: [number, number] = [-1, 1]
const FLOOR = 1e-8

/**
 * Generalised policy iteration on a gridworld, step by step: every improvement makes the policy greedy with respect to
 * the current values, then m sweeps of the policy's Bellman expectation backup move the values towards its value.
 */
export function GpiStepper() {
  const t = useTokens()
  const { values: fig, set } = useParams({ m: 3, gamma: 0.9, noise: 0.2, step: -0.02 })
  const { m, gamma, noise, step } = fig

  // Arrival at a terminal pays the step reward; the planners add the terminal's value (+1 goal, −1 trap), discounted.
  const task = useMemo(
    () =>
      gridTask(ROWS, {
        slip: noise,
        gamma,
        stepReward: step,
        goalReward: step,
        trapReward: step,
        hazard: 'end',
        terminalValue: (c) => (c === GOAL ? 1 : c === TRAP ? -1 : 0),
      }),
    [gamma, noise, step],
  )
  const mdp = useMemo(() => omaiMdp(task.model), [task])
  const active = useMemo(() => Array.from(task.model.terminal, (x) => (x === 1 ? 0 : 1)), [task])
  const { frames } = useMemo(() => gpiTrace(mdp, { sweepsPerImprovement: m, active }), [mdp, m, active])
  const reference = useMemo(() => gpiTrace(mdp, { sweepsPerImprovement: 1, active }).frames, [mdp, active])

  const walk = usePlayback(frames.length, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [frames, pause, seek])
  const k = Math.min(walk.frame, frames.length - 1)
  const f = frames[k]
  const V = useMemo(() => withTerminalValues(task.model, f.V), [task, f])
  const last = frames[frames.length - 1]

  const buildGrid = useCallback(
    (fg: Figure) =>
      cartesian(
        [
          // The start cell has a policy arrow, so its S goes in the cell's top-left corner rather than over the arrow.
          ...gridLayers(t, {
            width: task.width,
            height: task.height,
            kinds: task.kinds.map((kind) => (kind === 'start' ? ('open' as const) : kind)),
            values: V,
            range: RANGE,
            label: '$V$',
            policy: f.policy,
          }),
          points([
            {
              x: [(START % WIDTH) - 0.3],
              y: [Math.floor(START / WIDTH) + 0.27],
              labels: ['S'],
              labelPosition: 'inside',
              labelColour: t.fg,
              labelWeight: 'bold',
              labelSize: 10,
              symbol: 'none',
            },
          ]),
        ],
        { figure: fg, ...gridAxes(task.width, task.height) },
      ),
    [task, V, f, t],
  )

  // ‖V − v_*‖∞ against evaluation sweeps; improvements sit on the curve without moving it.
  const buildError = useCallback(
    (fg: Figure) => {
      const err = (x: number) => Math.max(x, FLOOR)
      const improvements = frames.filter((fr) => fr.phase === 'improve')
      const top = 10 ** Math.ceil(Math.log10(Math.max(...frames.map((fr) => err(fr.error)), 1e-6)))
      return cartesian(
        [
          lines([
            ...(m > 1
              ? [
                  {
                    name: 'value iteration ($m = 1$)',
                    x: reference.map((fr) => fr.sweeps),
                    y: reference.map((fr) => err(fr.error)),
                    colour: t.muted,
                    width: 1.5,
                    dash: 'dashed' as const,
                  },
                ]
              : []),
            {
              name: `$m = ${m}$`,
              x: frames.map((fr) => fr.sweeps),
              y: frames.map((fr) => err(fr.error)),
              colour: t.tab0,
              width: 2,
            },
          ]),
          points([
            {
              name: 'improvement',
              x: improvements.map((fr) => fr.sweeps),
              y: improvements.map((fr) => err(fr.error)),
              colour: t.tab1,
              size: 6,
            },
          ]),
          points([{ name: 'now', x: [f.sweeps], y: [err(f.error)], colour: t.fg, symbol: 'diamond', size: 12 }]),
        ],
        {
          figure: fg,
          x: {
            label: 'evaluation sweeps',
            limits: [0, Math.max(2, last.sweeps, m > 1 ? reference[reference.length - 1].sweeps : 0)],
          },
          y: { label: '$\\|V - v_*\\|_\\infty$', scale: 'log', limits: [FLOOR, top] },
        },
      )
    },
    [frames, reference, f, m, last, t],
  )

  const phase =
    f.phase === 'start'
      ? 'start: V = 0, every arrow up'
      : f.phase === 'improve'
        ? `improvement ${f.round}: ${f.changed} action${f.changed === 1 ? '' : 's'} changed`
        : `evaluation sweep ${f.sweepInRound} of ${m}`

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Generalised policy iteration on a gridworld"
      caption={
        'Left: colour is the value table $V$ and arrows are the policy $\\pi$. Each improvement makes $\\pi$ greedy with respect to $V$, keeping an action that is already among the best; each evaluation sweep applies the Bellman expectation backup of $\\pi$ once to every state, starting from the current $V$. Terminal cells pay +1 (goal) or −1 (trap) and end the episode; every other move pays the step reward, and with noise a move goes sideways. Right: the largest error $\\|V - v_*\\|_\\infty$ against the evaluation sweeps made; dots mark the improvements. $m = 1$ is value iteration (the dashed line); a large $m$ approaches policy iteration, which spends many sweeps evaluating early, poor policies exactly. Step through the walk with the player.'
      }
      controls={
        <>
          <NumberField
            label="sweeps per improvement $m$"
            value={m}
            onChange={(v) => set({ m: v })}
            min={1}
            max={50}
            step={1}
            integer
            ladder={[1, 2, 3, 5, 10, 20, 50]}
          />
          <NumberField
            label="discount $\gamma$"
            value={gamma}
            onChange={(v) => set({ gamma: v })}
            min={0.5}
            max={0.99}
            step={0.01}
          />
          <NumberField
            label="noise (sideways probability)"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.6}
            step={0.02}
          />
          <NumberField
            label="step reward"
            value={step}
            onChange={(v) => set({ step: v })}
            min={-0.2}
            max={0}
            step={0.01}
          />
          <div className="w-full">
            <Player controller={walk} stamp={(i) => `frame ${i}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'phase', value: phase },
        { label: 'sweeps so far', value: String(f.sweeps) },
        { label: 'improvements so far', value: String(f.round) },
        { label: '$\\|V - v_*\\|_\\infty$', value: formatNumber(f.error) },
        { label: 'states with a non-optimal action', value: String(f.wrong) },
        { label: 'sweeps until done', value: String(last.sweeps) },
        { label: '$V$ at bottom-left', value: formatNumber(V[START]) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-[3fr_2fr]">
        <div className="min-w-0" role="img" aria-label="Gridworld value table with policy arrows">
          <ResponsiveChart aspect={(WIDTH + 1.6) / HEIGHT} build={buildGrid} />
        </div>
        <ResponsiveChart
          className="min-w-0"
          aspect={288 / 340}
          narrowAspect={1.4}
          narrowBelow={200}
          build={buildError}
        />
      </div>
    </FigureFrame>
  )
}
