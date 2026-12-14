import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

/** P(at least two of n share a value) when each is uniform on d values, exactly. */
function exactMatch(n: number, d: number): number {
  let none = 1
  for (let k = 0; k < n; k++) none *= (d - k) / d
  return 1 - none
}

const approxMatch = (n: number, d: number) => 1 - Math.exp((-n * (n - 1)) / (2 * d))

/** Exact and approximate collision probability against group size, checked by simulation at the chosen size. */
export function BirthdayCurve() {
  const tk = useTokens()
  const { values: state, set } = useParams({ n: 23, days: 365, trials: 2000, seed: 1 })
  const nMax = Math.min(state.days + 1, Math.ceil(4 * Math.sqrt(state.days)))
  const people = Math.min(state.n, nMax)

  const curves = useMemo(() => {
    const ns = Array.from({ length: nMax }, (_, i) => i + 1)
    return { ns, exact: ns.map((k) => exactMatch(k, state.days)), approx: ns.map((k) => approxMatch(k, state.days)) }
  }, [state.days, nMax])

  const simulated = useMemo(() => {
    const draws = new Generator(keyFromPath(0, state.seed))
    const uniform = () => item(draws.uniform([]))
    let hits = 0
    const seen = new Uint32Array(state.days)
    for (let t = 1; t <= state.trials; t++) {
      for (let k = 0; k < people; k++) {
        const day = Math.floor(uniform() * state.days)
        // Stamping with the trial number avoids clearing the array between trials.
        if (seen[day] === t) {
          hits++
          break
        }
        seen[day] = t
      }
    }
    return hits / state.trials
  }, [state.days, people, state.trials, state.seed])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'exact', x: curves.ns, y: curves.exact, colour: tk.tab0 },
            { name: '1 − exp(−n(n − 1)/2d)', x: curves.ns, y: curves.approx, dash: 'dashed', colour: tk.tab1 },
          ]),
          points([{ name: 'simulated', x: [people], y: [simulated], colour: tk.fg }]),
        ],
        {
          figure: fig,
          x: { label: 'people n', limits: [1, nMax] },
          y: { label: 'P(some pair shares)', limits: [0, 1] },
        },
      ),
    [curves, people, simulated, nMax, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="How many people until a shared birthday?"
      caption="Probability that at least two of $n$ people share a birthday, when each birthday is uniform on $d$ days. Drag the line labelled $n$, or use its slider, to pick a group size; the ink marker is the share of simulated groups with a match. The curve passes one half near $n = 1.18\sqrt{d}$."
      controls={
        <>
          <NumberField label="people n" value={state.n} onChange={(n) => set({ n })} min={2} max={200} integer />
          <NumberField
            label="days d"
            value={state.days}
            onChange={(days) => set({ days })}
            min={20}
            max={2000}
            step={5}
            integer
          />
          <NumberField
            label="simulated groups"
            value={state.trials}
            onChange={(trials) => set({ trials })}
            min={200}
            max={20000}
            step={200}
            integer
          />
          <NumberField label="seed" value={state.seed} onChange={(seed) => set({ seed })} min={0} max={30} integer />
        </>
      }
      readouts={[
        { label: 'exact', value: formatNumber(exactMatch(people, state.days)) },
        { label: 'approximation', value: formatNumber(approxMatch(people, state.days)) },
        { label: 'simulated', value: formatNumber(simulated) },
        { label: '1.18√d', value: formatNumber(1.1774 * Math.sqrt(state.days)) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggableLine
            colour={tk.tab2}
            axis="x"
            value={people}
            onChange={(x) => set({ n: Math.min(Math.max(Math.round(x), 2), nMax) })}
            min={2}
            max={nMax}
            step={1}
            label="n"
          />
        }
      />
    </FigureFrame>
  )
}
