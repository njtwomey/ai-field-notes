import { Minus, Plus } from 'lucide-react'
import { useCallback, useEffect, useMemo, useState } from 'react'
import { Button } from '@/components/ui/button'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, Player, ResponsiveChart, usePlayback, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { digraph, isStronglyConnected } from 'omai-engine/graph'
import { bradleyTerryLogLik, bradleyTerryMM } from '../_shared/skill'

const NAMES = ['A', 'B', 'C', 'D']
const MAX_ITER = 25
/** Player frames per MM iteration; the iterates are interpolated in between. */
const PER = 8
const FRAMES = MAX_ITER * PER + 1
const START = [
  [0, 2, 3, 1],
  [1, 0, 2, 2],
  [0, 1, 0, 2],
  [1, 1, 1, 0],
]

/** True when every player can reach every other along "beat" edges: Ford's condition for a finite MLE. */
function stronglyConnected(wins: number[][]): boolean {
  const edges = wins.flatMap((row, i) => row.flatMap((w, j) => (i !== j && w > 0 ? [[i, j] as [number, number]] : [])))
  return isStronglyConnected(digraph(edges, { nodes: wins.length }))
}

export function BradleyTerryFit() {
  const tk = useTokens()
  const [wins, setWins] = useState(START)
  const playback = usePlayback(FRAMES, { fps: 60 })
  const { pause, seek } = playback

  const fit = useMemo(() => {
    const history = bradleyTerryMM(wins, MAX_ITER)
    return { history, ll: history.map((th) => bradleyTerryLogLik(wins, th)), ok: stronglyConnected(wins) }
  }, [wins])

  // A new table of results restarts the walk-through at iteration 0.
  useEffect(() => {
    pause()
    seek(0)
  }, [fit, pause, seek])

  const u = playback.frame / PER
  const k = Math.floor(u)
  const next = fit.history[Math.min(MAX_ITER, k + 1)]
  const now = fit.history[k].map((th, p) => th + (u - k) * (next[p] - th))

  const build = useCallback(
    (fig: Figure) => {
      const slots = [tk.tab0, tk.tab1, tk.tab2, tk.tab3]
      return cartesian(
        [
          lines(
            NAMES.map((name, p) => ({
              name,
              x: [...Array.from({ length: k + 1 }, (_, i) => i), u],
              y: [...fit.history.slice(0, k + 1).map((th) => th[p]), now[p]],
              colour: slots[p],
            })),
          ),
          points([{ name: `iteration ${k}`, x: NAMES.map(() => u), y: now, colour: tk.fg }]),
        ],
        {
          figure: fig,
          x: { label: 'MM iteration', limits: [0, MAX_ITER] },
          y: { label: 'log-strength θ', limits: [-2.5, 2.5] },
        },
      )
    },
    [fit, k, u, now, tk],
  )

  const change = (i: number, j: number, delta: number) =>
    setWins((w) => w.map((row, a) => row.map((v, b) => (a === i && b === j ? Math.max(0, v + delta) : v))))

  const theta = fit.history[k]
  const pAB = 1 / (1 + Math.exp(theta[1] - theta[0]))

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Fitting Bradley–Terry by Zermelo's iteration"
      playback={playback}
      caption="Each cell counts the wins of the row player over the column player; change them with the buttons. The chart shows the log-strengths $\theta$ after each MM iteration, centred to mean zero. Play to watch the iterations, or drag the vertical line to pick one. The log-likelihood rises at every step. Make a player lose every game, or win every game, and the strengths drift apart without converging: the maximum-likelihood estimate no longer exists."
      controls={
        <>
          <div className="w-full">
            <Player controller={playback} stamp={(f) => `iteration ${Math.floor(f / PER)}`} />
          </div>
          <Button variant="outline" size="sm" onClick={() => setWins(START)}>
            Reset results
          </Button>
        </>
      }
      readouts={[
        { label: 'log-likelihood at this iteration', value: formatNumber(fit.ll[k]) },
        { label: `after ${MAX_ITER}`, value: formatNumber(fit.ll[MAX_ITER]) },
        { label: 'P(A beats B)', value: formatNumber(pAB) },
        { label: 'finite MLE', value: fit.ok ? 'yes' : 'no: some group never loses to the rest' },
      ]}
    >
      <div className="flex flex-col gap-4">
        <table className="mx-auto text-xs tabular-nums">
          <thead>
            <tr>
              <th className="px-1 text-left font-normal text-muted-foreground">beat →</th>
              {NAMES.map((n) => (
                <th key={n} className="px-1 font-medium">
                  {n}
                </th>
              ))}
              <th className="px-1 font-normal text-muted-foreground">wins</th>
            </tr>
          </thead>
          <tbody>
            {wins.map((row, i) => (
              <tr key={NAMES[i]}>
                <th className="px-1 text-left font-medium">{NAMES[i]}</th>
                {row.map((v, j) => (
                  <td key={NAMES[j]} className="px-0.5 py-0.5">
                    {i === j ? (
                      <span className="block text-center text-muted-foreground">–</span>
                    ) : (
                      <span className="flex items-center gap-0.5">
                        <Button
                          variant="ghost"
                          size="icon-xs"
                          aria-label={`one fewer win for ${NAMES[i]} over ${NAMES[j]}`}
                          disabled={v === 0}
                          onClick={() => change(i, j, -1)}
                        >
                          <Minus />
                        </Button>
                        <span className="w-3 text-center font-mono">{v}</span>
                        <Button
                          variant="ghost"
                          size="icon-xs"
                          aria-label={`one more win for ${NAMES[i]} over ${NAMES[j]}`}
                          disabled={v >= 9}
                          onClick={() => change(i, j, 1)}
                        >
                          <Plus />
                        </Button>
                      </span>
                    )}
                  </td>
                ))}
                <td className="px-1 text-center font-mono">{row.reduce((a, b) => a + b, 0)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <ResponsiveChart
          aspect={720 / 280}
          build={build}
          overlay={
            <DraggableLine
              colour={tk.tab4}
              axis="x"
              value={u}
              min={0}
              max={MAX_ITER}
              step={1}
              label="iteration"
              onChange={(v) => {
                pause()
                seek(Math.max(0, Math.min(MAX_ITER, Math.round(v))) * PER)
              }}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
