import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { forwardBackward, simulate, viterbi, type Casino } from './hmm'

/** A 0/1 sequence as a step line, so each roll's state covers the width of that roll. */
function steps(values: number[]): { x: number[]; y: number[] } {
  return {
    x: values.flatMap((_, t) => [t + 0.5, t + 1.5]),
    y: values.flatMap((v) => [v, v]),
  }
}

/** Simulates the casino, then decodes the hidden die from the rolls alone with forward–backward and Viterbi. */
export function CasinoDecoder() {
  const tk = useTokens()
  const { values: state, set } = useParams({ toLoaded: 0.05, toFair: 0.1, loadedSix: 0.5, rolls: 300, seed: 1 })

  const result = useMemo(() => {
    const model: Casino = { toLoaded: state.toLoaded, toFair: state.toFair, loadedSix: state.loadedSix }
    const sim = simulate(model, state.rolls, state.seed)
    const { posterior, logLikelihood } = forwardBackward(model, sim.rolls)
    const path = viterbi(model, sim.rolls)
    const agree = (guess: number[]) => guess.filter((g, t) => g === sim.states[t]).length / state.rolls
    return {
      sim,
      posterior,
      path,
      logLikelihood,
      posteriorAccuracy: agree(posterior.map((p) => (p > 0.5 ? 1 : 0))),
      viterbiAccuracy: agree(path),
      sixes: sim.rolls.filter((r) => r === 6).length / state.rolls,
      loaded: sim.states.filter((s) => s === 1).length / state.rolls,
    }
  }, [state.toLoaded, state.toFair, state.loadedSix, state.rolls, state.seed])

  const buildRolls = useCallback(
    (fig: Figure) => {
      const ts = result.sim.rolls.map((_, t) => t + 1)
      // One point set per die, each in its own colour and marker.
      const byDie = (die: number) => ({
        x: ts.filter((_, t) => result.sim.states[t] === die),
        y: result.sim.rolls.filter((_, t) => result.sim.states[t] === die),
      })
      const sets = [
        { name: 'fair die', ...byDie(0), colour: tk.tab0, symbol: 'circle' },
        { name: 'loaded die', ...byDie(1), colour: tk.tab1, symbol: 'rect' },
      ].filter((p) => p.x.length > 0)
      return cartesian([points(sets.map((p) => ({ ...p, size: 5 })))], {
        figure: fig,
        x: { label: 'roll', limits: [0, state.rolls + 1] },
        y: { label: 'face', limits: [0.5, 6.5] },
      })
    },
    [result, state.rolls, tk],
  )

  const buildDecoded = useCallback(
    (fig: Figure) => {
      const ts = result.posterior.map((_, t) => t + 1)
      return cartesian(
        [
          lines([
            { name: 'true die (loaded = 1)', ...steps(result.sim.states), area: true, colour: tk.tab2 },
            { name: 'P(loaded | all rolls)', x: ts, y: result.posterior, colour: tk.tab0 },
            { name: 'Viterbi path', ...steps(result.path), dash: 'dashed', colour: tk.tab1 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'roll', limits: [0, state.rolls + 1] },
          y: { label: 'loaded', limits: [-0.05, 1.05] },
        },
      )
    },
    [result, state.rolls, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Decoding the dishonest casino"
      caption="The top chart shows the simulated rolls, marked by the die that produced them; the decoder never sees the marks. The bottom chart shows the true die (shaded), the forward–backward posterior probability that each roll came from the loaded die, and the Viterbi path. Both decoders use the true model parameters. Short loaded runs are hard to detect: a few sixes in a row are also common with a fair die."
      controls={
        <>
          <NumberField
            label="P(fair → loaded)"
            value={state.toLoaded}
            onChange={(toLoaded) => set({ toLoaded })}
            min={0.01}
            max={0.3}
            step={0.01}
          />
          <NumberField
            label="P(loaded → fair)"
            value={state.toFair}
            onChange={(toFair) => set({ toFair })}
            min={0.01}
            max={0.5}
            step={0.01}
          />
          <NumberField
            label="P(six | loaded)"
            value={state.loadedSix}
            onChange={(loadedSix) => set({ loadedSix })}
            min={0.2}
            max={0.9}
            step={0.05}
          />
          <NumberField
            label="rolls"
            value={state.rolls}
            onChange={(rolls) => set({ rolls })}
            min={50}
            max={600}
            step={10}
            integer
          />
          <NumberField label="seed" value={state.seed} onChange={(seed) => set({ seed })} min={0} max={30} integer />
        </>
      }
      readouts={[
        { label: 'share of sixes', value: formatNumber(result.sixes) },
        { label: 'time on loaded die', value: formatNumber(result.loaded) },
        { label: 'posterior decoding correct', value: formatNumber(result.posteriorAccuracy) },
        { label: 'Viterbi correct', value: formatNumber(result.viterbiAccuracy) },
        { label: 'log P(rolls)', value: formatNumber(result.logLikelihood) },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 170} narrowAspect={2.6} build={buildRolls} />
        <ResponsiveChart aspect={720 / 240} narrowAspect={1.8} build={buildDecoded} />
      </div>
    </FigureFrame>
  )
}
