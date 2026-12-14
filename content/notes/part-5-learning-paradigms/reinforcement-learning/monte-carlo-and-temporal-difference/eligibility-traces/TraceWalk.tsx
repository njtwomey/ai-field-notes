import { useCallback, useEffect, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { rmsError, traceEpisode, type TraceKind, trueValues, WALK19, walkEpisodes } from '../_shared/random-walk'

const TRACES: { value: TraceKind; label: string }[] = [
  { value: 'accumulating', label: 'accumulating' },
  { value: 'replacing', label: 'replacing' },
  { value: 'dutch', label: 'dutch (true online)' },
]
const STATES = Array.from({ length: WALK19.n }, (_, i) => i + 1)
const TRUE = trueValues(WALK19)

/** One episode of TD(λ) on the 19-state random walk, step by step: the traces over time and the values they update. */
export function TraceWalk() {
  const t = useTokens()
  const { values, set } = useParams({
    lambda: 0.8,
    alpha: 0.1,
    gamma: 1,
    trace: 'accumulating' as TraceKind,
    episode: 0,
    seed: 1,
  })
  const { lambda, alpha, gamma, trace, episode, seed } = values

  const walkThrough = useMemo(() => {
    const run = walkEpisodes(WALK19, 1, episode + 1, seed)[0]
    return traceEpisode(WALK19, { lambda, alpha, gamma, trace }, run, episode)
  }, [lambda, alpha, gamma, trace, episode, seed])
  const steps = walkThrough.steps
  const T = steps.length

  const walk = usePlayback(T + 1, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [walkThrough, pause, seek])
  const k = Math.min(walk.frame, T)
  const now = k === 0 ? undefined : steps[k - 1]
  const V = now === undefined ? walkThrough.start : now.values

  const time = useMemo(() => Array.from({ length: T }, (_, i) => i + 1), [T])
  const peak = useMemo(() => Math.max(1, ...steps.flatMap((s) => s.traces)), [steps])
  const buildTraces = useCallback(
    (fig: Figure) => {
      // Rows are states (row 0 = state 1, at the bottom); columns are time steps, blank after the playhead.
      const z = STATES.map((_, s) => steps.map((step, i) => (i < k ? step.traces[s] : Number.NaN)))
      const path = steps.slice(0, k)
      return cartesian(
        [
          ...(T === 0
            ? []
            : [
                heatmap(z, {
                  x: time,
                  y: STATES,
                  smooth: 'cells',
                  ramp: palette.sequential,
                  range: [0, peak],
                  label: 'trace $e(s)$',
                  cellText: (v, row, col) => `step ${col + 1}, state ${row + 1}: trace ${formatNumber(v)}`,
                }),
              ]),
          ...(path.length === 0
            ? []
            : [
                lines([
                  {
                    name: 'state left at each step',
                    x: path.map((_, i) => i + 1),
                    y: path.map((s) => s.state + 1),
                    colour: t.fg,
                    width: 1,
                  },
                ]),
              ]),
        ],
        {
          figure: fig,
          x: { label: 'time step', limits: [0.5, Math.max(T, 1) + 0.5] },
          y: { label: 'state', limits: [0.5, WALK19.n + 0.5] },
        },
      )
    },
    [steps, k, T, time, peak, t.fg],
  )
  const buildValues = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true value', x: STATES, y: TRUE, colour: t.muted, dash: 'dashed' },
            { name: 'before the episode', x: STATES, y: walkThrough.start, colour: t.muted, width: 1 },
            { name: '$V$ after this step', x: STATES, y: V, colour: t.tab0, markers: true },
          ]),
          ...(now === undefined
            ? []
            : [
                points([
                  {
                    name: 'state just left',
                    x: [now.state + 1],
                    y: [V[now.state]],
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 9,
                  },
                ]),
              ]),
        ],
        {
          figure: fig,
          x: { label: 'state', limits: [0.5, WALK19.n + 0.5] },
          y: { label: 'value', limits: [-1.05, 1.05] },
        },
      ),
    [V, now, walkThrough.start, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="TD($\lambda$) traces on the 19-state random walk"
      caption={`One episode of the random walk on 19 states (reward −1 off the left end, +1 off the right end, 0 otherwise), learned by TD($\\lambda$) after the earlier episodes of the same run. Top: the trace of each state (rows) after each step (columns), with the walk in ink. A state's trace jumps when the walk leaves it and decays by $\\gamma\\lambda = ${formatNumber(gamma * lambda)}$ per step. Accumulating traces add 1 on each visit and exceed 1 for a state left repeatedly; replacing traces reset to 1; dutch traces add slightly less than 1. Every TD error updates all states in proportion to their traces, but on this walk only the last step has a non-zero error until values have been learned, so the first episode changes only states near its end. Bottom: the values after the current step against the true values (dashed). Drag the playhead or use the player.`}
      controls={
        <>
          <NumberField
            label="$\lambda$"
            value={lambda}
            onChange={(v) => set({ lambda: v })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField
            label="step size $\alpha$"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0.01}
            max={1}
            step={0.01}
            ladder={[0.05, 0.1, 0.2, 0.4]}
          />
          <NumberField
            label="discount $\gamma$"
            value={gamma}
            onChange={(v) => set({ gamma: v })}
            min={0.5}
            max={1}
            step={0.01}
          />
          <Choice label="trace" value={trace} options={TRACES} onChange={(v) => set({ trace: v })} width="auto" />
          <NumberField
            label="episode shown (earlier ones learned first)"
            value={episode}
            onChange={(v) => set({ episode: v })}
            min={0}
            max={50}
            step={1}
            integer
            ladder={[0, 1, 5, 20]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
          <div className="w-full">
            <Player controller={walk} stamp={(i) => `step ${Math.min(i, T)} of ${T}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'step', value: `${k} of ${T}` },
        { label: 'state left', value: now === undefined ? '–' : String(now.state + 1) },
        { label: 'reward', value: now === undefined ? '–' : formatNumber(now.reward) },
        { label: 'TD error $\\delta$', value: now === undefined ? '–' : formatNumber(now.delta) },
        { label: 'RMS error of $V$', value: formatNumber(rmsError(V, TRUE)) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.3}
        build={buildTraces}
        overlay={
          <DraggableLine
            colour={t.tab1}
            axis="x"
            value={k}
            onChange={(x) => {
              pause()
              seek(Math.min(T, Math.max(0, Math.round(x))))
            }}
            min={0}
            max={T}
            step={1}
            label="playhead"
          />
        }
      />
      <ResponsiveChart aspect={720 / 240} narrowAspect={1.4} build={buildValues} />
    </FigureFrame>
  )
}
