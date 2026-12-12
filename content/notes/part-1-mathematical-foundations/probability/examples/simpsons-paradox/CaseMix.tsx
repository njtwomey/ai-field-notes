import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  onGraph,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

/** Success rates by stone size, from Charig et al. (1986). A is open surgery, B is percutaneous nephrolithotomy. */
const RATES = {
  A: { small: 81 / 87, large: 192 / 263 },
  B: { small: 234 / 270, large: 55 / 80 },
}

const overall = (t: keyof typeof RATES, largeShare: number) =>
  (1 - largeShare) * RATES[t].small + largeShare * RATES[t].large

/**
 * Each treatment's overall success rate is a weighted average of its two stratum rates, so it lies on the segment
 * between them, at the treatment's share of large stones. Dragging a point changes that case mix.
 */
export function CaseMix() {
  const tk = useTokens()
  const { values: state, set } = useParams({ mixA: 263 / 350, mixB: 80 / 350, patients: 350, seed: 1 })

  const simulated = useMemo(() => {
    const draws = new Generator(keyFromPath(0, state.seed))
    const uniform = () => item(draws.uniform([]))
    const arm = (t: keyof typeof RATES, share: number) => {
      let successes = 0
      for (let k = 0; k < state.patients; k++) {
        const rate = uniform() < share ? RATES[t].large : RATES[t].small
        if (uniform() < rate) successes++
      }
      return successes / state.patients
    }
    return { A: arm('A', state.mixA), B: arm('B', state.mixB) }
  }, [state.mixA, state.mixB, state.patients, state.seed])

  const a = overall('A', state.mixA)
  const b = overall('B', state.mixB)
  const snap = (v: number) => Number((Math.round(Math.min(Math.max(v, 0), 1) / 0.001) * 0.001).toFixed(3))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'A: open surgery', x: [0, 1], y: [RATES.A.small, RATES.A.large], colour: tk.tab0 },
            { name: 'B: nephrolithotomy', x: [0, 1], y: [RATES.B.small, RATES.B.large], colour: tk.tab1 },
          ]),
          points([
            {
              x: [state.mixA, state.mixB],
              y: [a, b],
              symbol: 'none',
              labels: ['A overall', 'B overall'],
              labelOffset: [6, -12],
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'share of patients with large stones', limits: [0, 1] },
          y: { label: 'success rate', limits: [0.6, 1] },
        },
      ),
    [state.mixA, state.mixB, a, b, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Success rate against case mix"
      caption="Each line joins a treatment's success rate for small stones (left) and for large stones (right). A is better in both groups, so its line is higher everywhere. Each dot is a treatment's overall success rate, placed at its share of large stones. In the study, A treated mostly large stones, so its dot sits low on a higher line. Drag the dots to change the case mix: with equal mixes, A wins overall too."
      controls={
        <>
          <NumberField
            label="A: share of large stones"
            value={state.mixA}
            onChange={(mixA) => set({ mixA })}
            min={0}
            max={1}
            step={0.001}
          />
          <NumberField
            label="B: share of large stones"
            value={state.mixB}
            onChange={(mixB) => set({ mixB })}
            min={0}
            max={1}
            step={0.001}
          />
          <NumberField
            label="simulated patients per arm"
            value={state.patients}
            onChange={(patients) => set({ patients })}
            min={50}
            max={5000}
            step={50}
            integer
          />
          <NumberField label="seed" value={state.seed} onChange={(seed) => set({ seed })} min={0} max={30} integer />
        </>
      }
      readouts={[
        { label: 'A overall, exact', value: formatNumber(a) },
        { label: 'B overall, exact', value: formatNumber(b) },
        { label: 'A overall, simulated', value: formatNumber(simulated.A) },
        { label: 'B overall, simulated', value: formatNumber(simulated.B) },
        { label: 'better overall', value: a > b ? 'A' : a < b ? 'B' : 'tie' },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 320}
        narrowAspect={1.4}
        build={build}
        overlay={
          <DraggablePoints
            points={[
              [state.mixA, a],
              [state.mixB, b],
            ]}
            constrainEach={(k) => onGraph((x) => overall(k === 0 ? 'A' : 'B', x), [0, 1])}
            colour={(k) => (k === 0 ? tk.tab0 : tk.tab1)}
            labels={['A overall', 'B overall']}
            onChange={(pts) => {
              const [pa, pb] = pts
              set({ mixA: snap(pa?.[0] ?? state.mixA), mixB: snap(pb?.[0] ?? state.mixB) })
            }}
          />
        }
      />
    </FigureFrame>
  )
}
