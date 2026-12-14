/**
 * Forward–backward and Viterbi on the occasionally dishonest casino: the rolls come from omai-engine's
 * `dishonestCasino` dataset (with its generating hidden Markov model in the truth), and both decoders are the engine's
 * chain inference (`hmmChain`, `forwardBackward`, `viterbi` from omai-engine/pgm).
 */
import { useCallback, useMemo } from 'react'
import { generate } from 'omai-engine/data'
import { dishonestCasino } from 'omai-engine/datasets'
import { forwardBackward, hmmChain, viterbi, type HiddenMarkovModel } from 'omai-engine/pgm'
import { keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  type ReadoutItem,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { slot } from '@lab/kit/plot/data'

/** Draw `n` rolls (faces 0 to 5) and the dice that produced them (0 fair, 1 loaded). */
function rollsOf(n: number, seed: number) {
  const { data, truth } = generate(dishonestCasino, { knobs: { length: n }, key: keyFromPath(0, 'casino', seed) })
  const latents = truth.latents as { states: number[] }
  const model = (truth.extra as { model: HiddenMarkovModel }).model
  return { rolls: toFlat(data.x), states: [...latents.states], model }
}

/** Forward–backward and Viterbi on rolls of the occasionally dishonest casino. */
export function CasinoSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ n: 200, seed: 1, showFiltered: false as boolean })
  const data = useMemo(() => rollsOf(v.n, v.seed), [v.n, v.seed])
  // The HMM's chain potentials for these rolls; forward–backward and Viterbi run on any chain.
  const chain = useMemo(() => hmmChain(data.model, data.rolls), [data])
  const fb = useMemo(() => forwardBackward(chain), [chain])
  const vit = useMemo(() => viterbi(chain), [chain])
  const view = useMemo(() => {
    const truth = data.states
    const path = vit.path
    const t = data.rolls.map((_, i) => i)
    const byDie = (k: number) => t.filter((i) => truth[i] === k)
    return {
      t,
      fair: byDie(0),
      loaded: byDie(1),
      faces: data.rolls.map((o) => o + 1),
      truth,
      smoothed: fb.posteriors.map((r) => r[1] ?? 0),
      filtered: fb.forward.map((r) => r[1] ?? 0),
      path,
      // Lifted slightly so the path stays visible where it runs along 0 or 1.
      lifted: path.map((k) => k * 1.04),
    }
  }, [data, fb, vit])
  const accuracy = (xs: readonly number[]) => xs.filter((x, i) => x === view.truth[i]).length / xs.length
  const buildRolls = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            {
              name: 'fair die',
              x: view.fair,
              y: view.fair.map((i) => view.faces[i] ?? 0),
              colour: slot(t, 0),
              size: 4,
              opacity: 0.7,
            },
            {
              name: 'loaded die',
              x: view.loaded,
              y: view.loaded.map((i) => view.faces[i] ?? 0),
              colour: slot(t, 1),
              size: 4,
              opacity: 0.7,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'roll', limits: [0, v.n - 1] },
          y: { label: 'face', limits: [0.5, 6.5] },
          tooltip: 'axis',
        },
      ),
    [view, t, v.n],
  )
  const buildPosterior = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true state (loaded = 1)', x: view.t, y: view.truth, colour: t.muted, width: 0, area: 0.15 },
            { name: 'p(loaded | all rolls)', x: view.t, y: view.smoothed, colour: slot(t, 0) },
            ...(v.showFiltered
              ? [
                  {
                    name: 'p(loaded | rolls so far)',
                    x: view.t,
                    y: view.filtered,
                    colour: slot(t, 2),
                    dash: 'dashed' as const,
                  },
                ]
              : []),
            { name: 'Viterbi path', x: view.t, y: view.lifted, colour: slot(t, 1) },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'roll', limits: [0, v.n - 1] },
          y: { label: 'p(loaded)', limits: [0, 1.1] },
          tooltip: 'axis',
        },
      ),
    [view, t, v.n, v.showFiltered],
  )
  const readouts: ReadoutItem[] = [
    { label: 'log p(rolls)', value: formatNumber(fb.logLikelihood) },
    {
      label: 'posterior decoding accuracy',
      value: formatNumber(accuracy(view.smoothed.map((p) => (p > 0.5 ? 1 : 0)))),
    },
    { label: 'Viterbi accuracy', value: formatNumber(accuracy(view.path)) },
  ]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Forward–backward and Viterbi on the dishonest casino"
      purpose="Forward–backward gives each roll's posterior probability of the loaded die from all the rolls; Viterbi gives the single most probable sequence of dice; both recover the switches the rolls alone hide."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <span className="text-xs font-medium text-muted-foreground">1 · rolls</span>
            <NumberField label="rolls" value={v.n} onChange={(n) => set({ n })} min={20} max={400} step={10} integer />
            <NumberField
              label="seed"
              value={v.seed}
              onChange={(seed) => set({ seed })}
              min={1}
              max={50}
              step={1}
              integer
            />
          </div>
          <div className="flex flex-wrap items-end gap-3">
            <span className="text-xs font-medium text-muted-foreground">2 · reveal</span>
            <Toggle
              label="filtered probability"
              value={v.showFiltered}
              onChange={(showFiltered) => set({ showFiltered })}
            />
          </div>
        </div>
      }
      readouts={readouts}
      caption="The casino switches to a loaded die (a six half the time) with probability 0.05 per roll and back with 0.1 (Durbin et al. 1998). Top: the rolls, coloured by the die that produced them. Bottom: the grey band is the true die; the smoothed posterior uses every roll, forward and backward; the Viterbi path is the single best sequence, lifted slightly to stay visible. The filtered probability (a toggle) uses only the rolls so far, so it lags behind each switch."
    >
      <div className="flex flex-col gap-1">
        <ResponsiveChart aspect={720 / 200} narrowAspect={1.8} build={buildRolls} />
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.4} build={buildPosterior} />
      </div>
    </FigureFrame>
  )
}
