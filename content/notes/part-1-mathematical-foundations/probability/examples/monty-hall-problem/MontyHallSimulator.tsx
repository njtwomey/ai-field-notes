import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, type Range, unionRange } from 'omai-render/figure'
import { Choice, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

/** An axis range that grows to cover each new fit of the data and never shrinks, so the axis holds still. */
function useHeldRange(fit: Range): Range {
  const [held, setHeld] = useState<Range>(fit)
  const next = unionRange([held, fit]) ?? fit
  if (next[0] !== held[0] || next[1] !== held[1]) setHeld(next)
  return next
}

type Host = 'knows' | 'ignorant'

/**
 * Plays the game many times. The host opens every door except the player's and one other, so a switch always has one
 * door to go to. A host who knows where the car is never reveals it; an ignorant host opens doors at random, and games
 * in which he reveals the car are discarded.
 */
export function MontyHallSimulator() {
  const tk = useTokens()
  const { values: state, set } = useParams({ doors: 3, host: 'knows' as Host, games: 1000, seed: 1 })
  const { doors, host, games, seed } = state

  const result = useMemo(() => {
    const draws = new Generator(keyFromPath(0, seed))
    const uniform = () => item(draws.uniform([]))
    const pick = () => Math.floor(uniform() * doors)
    const x: number[] = []
    const stay: number[] = []
    const swap: number[] = []
    let played = 0
    let stayWins = 0
    let swapWins = 0
    let discarded = 0
    for (let g = 0; g < games; g++) {
      const car = pick()
      const first = pick()
      // The one other door left closed.
      let closed: number
      if (host === 'knows') {
        closed = car !== first ? car : (first + 1 + Math.floor(uniform() * (doors - 1))) % doors
      } else {
        closed = (first + 1 + Math.floor(uniform() * (doors - 1))) % doors
        if (car !== first && car !== closed) {
          discarded++
          continue
        }
      }
      played++
      if (car === first) stayWins++
      if (car === closed) swapWins++
      x.push(played)
      stay.push(stayWins / played)
      swap.push(swapWins / played)
    }
    const exactSwap = host === 'knows' ? (doors - 1) / doors : 0.5
    const exactStay = host === 'knows' ? 1 / doors : 0.5
    return { x, stay, swap, played, discarded, exactSwap, exactStay }
  }, [doors, host, games, seed])

  const gamesRange = useHeldRange(niceRange(extentOf([1, Math.max(result.played, 1)]) ?? [0, 1]))

  const build = useCallback(
    (fig: Figure) => {
      const ends = [1, Math.max(result.played, 1)]
      return cartesian(
        [
          lines([
            { name: 'switch', x: result.x, y: result.swap, colour: tk.tab0 },
            { name: 'stay', x: result.x, y: result.stay, colour: tk.tab1 },
            {
              name: 'exact, switch',
              x: ends,
              y: [result.exactSwap, result.exactSwap],
              dash: 'dashed',
              colour: tk.tab0,
            },
            { name: 'exact, stay', x: ends, y: [result.exactStay, result.exactStay], dash: 'dashed', colour: tk.tab1 },
          ]),
        ],
        { figure: fig, x: { label: 'games played', limits: gamesRange }, y: { label: 'share won', limits: [0, 1] } },
      )
    },
    [result, gamesRange, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Switch or stay, played many times"
      caption="Running share of games won by each strategy, against the number of games played. Dashed lines are the exact probabilities. With a host who knows, switching wins whenever the first pick was wrong. With an ignorant host, the games he spoils are discarded, and the remaining games favour neither strategy."
      controls={
        <>
          <NumberField
            label="doors"
            value={doors}
            onChange={(v) => set({ doors: v })}
            min={3}
            max={20}
            integer
            ladder={[3, 5, 10, 20]}
          />
          <Choice
            label="host"
            value={host}
            onChange={(v) => set({ host: v })}
            options={[
              { value: 'knows' as Host, label: 'knows' },
              { value: 'ignorant' as Host, label: 'ignorant' },
            ]}
          />
          <NumberField
            label="games"
            value={games}
            onChange={(v) => set({ games: v })}
            min={50}
            max={5000}
            step={50}
            integer
            ladder={[100, 1000, 5000]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} integer />
        </>
      }
      readouts={[
        { label: 'switch wins, exact', value: formatNumber(result.exactSwap) },
        { label: 'switch wins, simulated', value: formatNumber(result.swap.at(-1) ?? 0) },
        { label: 'stay wins, simulated', value: formatNumber(result.stay.at(-1) ?? 0) },
        { label: 'games discarded', value: result.discarded },
      ]}
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
