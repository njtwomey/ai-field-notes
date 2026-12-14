import { useCallback, useEffect, useMemo } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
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
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { keyFromPath } from 'omai-engine/random'
import { beliefRegions, beliefValue, pomdpValueIteration, simulatePomdp, TIGER, tigerPomdp } from 'omai-engine/rl'

const GRID = Array.from({ length: 201 }, (_, i) => i / 200)
const ACTION_NAMES = ['listen', 'open left', 'open right']
const OBSERVATION_NAMES = ['hear left', 'hear right']

/**
 * The tiger problem as a POMDP: the value of the planning horizon's alpha vectors over the belief P(tiger left), and
 * an episode of the policy they define, belief by belief, from a starting belief that can be dragged.
 */
export function TigerBelief() {
  const t = useTokens()
  const { values: fig, set } = useParams({ accuracy: 0.85, gamma: 0.95, horizon: 30, steps: 20, seed: 1, b0: 0.5 })
  const { accuracy, gamma, horizon, steps, seed, b0 } = fig
  const actionColour = useMemo(() => [t.tab0, t.tab1, t.tab2], [t])

  const pomdp = useMemo(() => tigerPomdp({ accuracy, gamma }), [accuracy, gamma])
  const alphas = useMemo(() => pomdpValueIteration(pomdp, horizon).layers[horizon], [pomdp, horizon])
  const regions = useMemo(() => beliefRegions(alphas), [alphas])
  const envelope = useMemo(() => GRID.map((b) => beliefValue(alphas, [b, 1 - b]).value), [alphas])
  const episode = useMemo(
    () => simulatePomdp(pomdp, alphas, [b0, 1 - b0], steps, keyFromPath(seed, 0)),
    [pomdp, alphas, b0, steps, seed],
  )

  const walk = usePlayback(steps + 1, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [episode, pause, seek])
  const k = Math.min(walk.frame, steps)
  const belief = episode.beliefs[k][0]
  const value = beliefValue(alphas, [belief, 1 - belief]).value
  const total = episode.rewards.slice(0, k).reduce((a, r) => a + r, 0)
  const last = k > 0 ? k - 1 : -1

  // Value axis: the envelope with a margin; the alpha lines run past it and are clipped.
  const vLimits = useMemo((): [number, number] => {
    const lo = Math.min(...envelope)
    const hi = Math.max(...envelope)
    const pad = Math.max(1, 0.15 * (hi - lo))
    return [lo - pad, hi + pad]
  }, [envelope])

  const buildValue = useCallback(
    (f: Figure) =>
      cartesian(
        [
          lines(
            alphas.map((al) => ({
              name: ACTION_NAMES[al.action],
              x: [0, 1],
              y: [al.values[TIGER.right], al.values[TIGER.left]],
              colour: actionColour[al.action],
              width: 1,
              opacity: 0.7,
            })),
          ),
          lines([{ name: '$V_H(b)$', x: GRID, y: envelope, colour: t.fg, width: 2.5 }]),
          points([{ name: 'current belief', x: [belief], y: [value], colour: t.fg, symbol: 'diamond', size: 12 }]),
        ],
        {
          figure: f,
          x: { label: 'belief $b$ = P(tiger left)', limits: [0, 1] },
          y: { label: 'value', limits: vLimits },
        },
      ),
    [alphas, envelope, belief, value, vLimits, t, actionColour],
  )

  const buildBelief = useCallback(
    (f: Figure) => {
      const ts = episode.beliefs.map((_, i) => i)
      const bs = episode.beliefs.map((b) => b[0])
      const opens = episode.actions.flatMap((a, i) => (a !== TIGER.listen && i < k ? [i] : []))
      return cartesian(
        [
          band(
            regions.map((r) => ({
              name: ACTION_NAMES[r.action],
              x: [0, steps],
              lower: [r.from, r.from],
              upper: [r.to, r.to],
              colour: actionColour[r.action],
              opacity: r.action === TIGER.listen ? 0.08 : 0.2,
            })),
          ),
          lines([
            { name: 'whole episode', x: ts, y: bs, colour: t.muted, width: 1 },
            {
              name: 'belief so far',
              x: ts.slice(0, k + 1),
              y: bs.slice(0, k + 1),
              colour: t.fg,
              width: 2,
              markers: true,
            },
          ]),
          ...(opens.length > 0
            ? [
                points(
                  [TIGER.openLeft, TIGER.openRight]
                    .map((door) => {
                      const at = opens.filter((i) => episode.actions[i] === door)
                      return {
                        name: ACTION_NAMES[door],
                        x: at,
                        y: at.map((i) => bs[i]),
                        colour: actionColour[door],
                        symbol: 'triangle',
                        size: 11,
                      }
                    })
                    .filter((s) => s.x.length > 0),
                ),
              ]
            : []),
          points([{ name: 'now', x: [k], y: [bs[k]], colour: t.fg, symbol: 'diamond', size: 12 }]),
        ],
        {
          figure: f,
          x: { label: 'step $t$', limits: [0, steps] },
          y: { label: 'P(tiger left)', limits: [0, 1] },
        },
      )
    },
    [episode, regions, steps, k, t, actionColour],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The tiger problem: beliefs and alpha vectors"
      caption={
        'Left: the horizon-$H$ value $V_H(b)$ (ink) is the upper envelope of the alpha vectors (thin lines, coloured by the action at the root of their plan), each linear in the belief $b$ = P(tiger left). Opening the right door is best when the tiger is almost surely on the left, opening the left door when it is almost surely on the right, and listening in between. Drag the vertical line to set the starting belief $b_0$. Right: one episode of the policy, starting from $b_0$. The shaded bands are the belief intervals where each action is chosen; each listen moves the belief by Bayes’ rule, and opening a door (triangle) resets it to 1/2. With accuracy 0.85 the agent opens a door once one side has been heard twice more than the other.'
      }
      controls={
        <>
          <NumberField
            label="listening accuracy"
            value={accuracy}
            onChange={(v) => set({ accuracy: v })}
            min={0.5}
            max={1}
            step={0.01}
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
            label="planning horizon $H$"
            value={horizon}
            onChange={(v) => set({ horizon: v })}
            min={1}
            max={100}
            step={1}
            integer
            ladder={[1, 2, 3, 4, 10, 30, 100]}
          />
          <NumberField
            label="episode steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={1}
            max={60}
            step={1}
            integer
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
            <Player controller={walk} stamp={(f) => `step ${f}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'step $t$', value: String(k) },
        { label: 'last action', value: last >= 0 ? ACTION_NAMES[episode.actions[last]] : '–' },
        {
          label: 'heard',
          value:
            last >= 0 && episode.actions[last] === TIGER.listen ? OBSERVATION_NAMES[episode.observations[last]] : '–',
        },
        { label: 'last reward', value: last >= 0 ? formatNumber(episode.rewards[last]) : '–' },
        { label: 'belief P(tiger left)', value: formatNumber(belief) },
        { label: 'tiger now behind', value: episode.states[k] === TIGER.left ? 'left door' : 'right door' },
        { label: 'total reward', value: formatNumber(total) },
        { label: 'alpha vectors at $H$', value: String(alphas.length) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 300}
          build={buildValue}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={b0}
              onChange={(v) => set({ b0: Math.round(Math.min(0.99, Math.max(0.01, v)) * 100) / 100 })}
              min={0.01}
              max={0.99}
              step={0.01}
              label="$b_0$"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 300} build={buildBelief} />
      </div>
    </FigureFrame>
  )
}
