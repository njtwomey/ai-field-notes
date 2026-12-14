import { useCallback, useEffect, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useJob,
  useParams,
  usePlayback,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { type BlackjackFrame, type BlackjackInput, type BlackjackMode, DEALER, SUMS } from '../_shared/blackjack'
import { useLastResult } from '../_shared/figure'

const MODES: { value: BlackjackMode; label: string }[] = [
  { value: 'evaluate', label: 'evaluate: stick on 20 or 21' },
  { value: 'control', label: 'control: exploring starts' },
]
const DEFAULT_EPISODES: Record<BlackjackMode, number> = { evaluate: 10000, control: 100000 }
const FRAMES = 40
const CARD_NAMES = ['A', '2', '3', '4', '5', '6', '7', '8', '9', '10']

/**
 * Monte Carlo on blackjack: first-visit prediction of a fixed policy, or control with exploring starts, run in the
 * stage worker and scrubbed by episode count.
 */
export function MonteCarloBlackjack() {
  const t = useTokens()
  const { values, set } = useParams({
    mode: 'evaluate' as BlackjackMode,
    episodes: DEFAULT_EPISODES.evaluate,
    ace: false as boolean,
    seed: 1,
  })
  const { mode, episodes, ace, seed } = values

  const stages = useMemo(() => {
    const input: BlackjackInput = { mode, episodes, seed, frames: FRAMES }
    return [
      contentStage<undefined, BlackjackFrame[]>({
        name: mode === 'evaluate' ? 'averaging returns' : 'improving the policy',
        module: 'monte-carlo-and-temporal-difference/_shared/blackjack',
        fn: 'blackjackRun',
        input: () => input,
      }),
    ]
  }, [mode, episodes, seed])
  const job = useJob<BlackjackFrame[]>({ stages, inputs: [mode, episodes, seed] })
  const frames = useLastResult(job.phase === 'done' ? job.result : undefined)
  const count = frames?.length ?? 1

  const walk = usePlayback(count, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [frames, pause, seek])
  const frame = frames?.[Math.min(walk.frame, count - 1)]
  const u = ace ? 1 : 0

  const ramp = useMemo(
    () => [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
    [t.mode],
  )
  const build = useCallback(
    (fig: Figure) => {
      const grid = frame?.values[u]
      const hits: number[][] =
        frame === undefined
          ? []
          : SUMS.flatMap((s, r) => DEALER.filter((_, c) => frame.hit[u][r][c] === 1).map((d) => [d, s]))
      return cartesian(
        [
          ...(grid === undefined
            ? []
            : [
                heatmap(grid, {
                  x: DEALER,
                  y: SUMS,
                  smooth: 'cells',
                  ramp,
                  centre: 0,
                  range: [-1, 1],
                  label: mode === 'evaluate' ? '$v(s)$' : '$\\max_a q(s, a)$',
                  cellText: (v, row, col) =>
                    `player ${SUMS[row]}, dealer ${CARD_NAMES[col]}${ace ? ', usable ace' : ''}: ${formatNumber(v)}`,
                }),
              ]),
          ...(hits.length === 0
            ? []
            : [
                points([
                  {
                    name: 'greedy action: hit',
                    x: hits.map((h) => h[0]),
                    y: hits.map((h) => h[1]),
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 6,
                  },
                ]),
              ]),
        ],
        {
          figure: fig,
          x: { label: "dealer's showing card (1 = ace)", limits: [0.5, 10.5] },
          y: { label: 'player sum', limits: [11.5, 21.5] },
        },
      )
    },
    [frame, u, ramp, mode, ace, t.fg],
  )

  const status =
    job.phase === 'running'
      ? ` Computing: ${Math.round(100 * job.progress)}%.`
      : job.phase === 'error'
        ? ` The run failed: ${String(job.error)}.`
        : ''
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title={mode === 'evaluate' ? 'Monte Carlo prediction on blackjack' : 'Monte Carlo control on blackjack'}
      caption={`Each cell is a blackjack state: the player's sum (12 to 21) and the dealer's showing card, with or without a usable ace (the toggle). Red cells are worth more than 0 (a win is +1, a loss −1), blue cells less. In evaluation mode each cell is the average return of the policy that sticks only on 20 or 21, over the first visits so far: the estimate is noisy where few episodes reached the cell, and the usable-ace states are rarer and stay noisy longer. In control mode the agent starts each episode in a random state with a random first action (exploring starts), then acts greedily on its action-value averages; ink diamonds mark the cells where the greedy action is to hit. Scrub the episode count with the player; the runs are computed in your browser.${status}`}
      controls={
        <>
          <Choice
            label="method"
            value={mode}
            options={MODES}
            onChange={(v) => set({ mode: v, episodes: DEFAULT_EPISODES[v] })}
            width="auto"
          />
          <NumberField
            label="episodes"
            value={episodes}
            onChange={(v) => set({ episodes: v })}
            min={1000}
            max={300000}
            step={1000}
            integer
            ladder={[1000, 10000, 100000, 300000]}
          />
          <Toggle label="usable ace" value={ace} onChange={(v) => set({ ace: v })} />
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
            <Player
              controller={walk}
              stamp={(k) => `${(frames?.[Math.min(k, count - 1)]?.episodes ?? 0).toLocaleString('en')} episodes`}
            />
          </div>
        </>
      }
      readouts={[
        { label: 'episodes so far', value: (frame?.episodes ?? 0).toLocaleString('en') },
        {
          label: '$v$(20, dealer 10), no usable ace',
          value: frame === undefined ? '…' : formatNumber(frame.values[0][8][9]),
        },
        {
          label: '$v$(13, dealer 2), no usable ace',
          value: frame === undefined ? '…' : formatNumber(frame.values[0][1][1]),
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 360} narrowAspect={1.1} build={build} />
    </FigureFrame>
  )
}
