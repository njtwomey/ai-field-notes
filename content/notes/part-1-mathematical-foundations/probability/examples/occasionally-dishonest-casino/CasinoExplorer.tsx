import { useCallback, useMemo, useState } from 'react'
import { generate } from 'omai-engine/data'
import { dishonestCasino } from 'omai-engine/datasets'
import { forwardBackward, type HiddenMarkovModel, hmmChain, viterbi } from 'omai-engine/pgm'
import { keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

type Inference = 'smoothed' | 'both'

const INFERENCE: { value: Inference; label: string }[] = [
  { value: 'smoothed', label: 'Smoothed posterior (all rolls)' },
  { value: 'both', label: 'Smoothed + filtered (online)' },
]

export function CasinoExplorer() {
  const tk = useTokens()
  const [n, setN] = useState(200)
  const [seed, setSeed] = useState(1)
  const [showFiltered, setShowFiltered] = useState(false)

  // The casino's rolls (faces 0 to 5) and true dice (0 fair, 1 loaded), with the generating model in the truth.
  const data = useMemo(() => {
    const g = generate(dishonestCasino, { knobs: { length: n }, key: keyFromPath(0, 'content/casino', seed) })
    return { faces: toFlat(g.data.x), states: toFlat(g.data.y), model: g.truth.extra?.['model'] as HiddenMarkovModel }
  }, [n, seed])
  const obs = data.faces

  const chain = useMemo(() => hmmChain(data.model, obs), [data, obs])
  const fb = useMemo(() => forwardBackward(chain), [chain])
  const vit = useMemo(() => viterbi(chain), [chain])

  const view = useMemo(() => {
    const truth = data.states
    const path = vit.path
    return {
      t: obs.map((_, i) => i + 1),
      faces: obs.map((o) => o + 1),
      truth,
      smoothed: fb.posteriors.map((r) => r[1]),
      filtered: fb.forward.map((r) => r[1]),
      path,
      lifted: path.map((k) => k * 1.02),
    }
  }, [data, obs, fb, vit])

  const accuracy = (xs: number[]) => xs.filter((x, i) => x === view.truth[i]).length / xs.length

  const buildFaces = useCallback(
    (fig: Figure) =>
      cartesian([points([{ name: 'roll', x: view.t, y: view.faces, colour: tk.tab0, size: 4, opacity: 0.7 }])], {
        figure: fig,
        // The roll axis spans the rolls of the current n.
        x: { label: 'roll number', limits: [1, n] },
        y: { label: 'observed face', limits: [0.5, 6.5] },
      }),
    [view, n, tk],
  )

  const buildPosterior = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true loaded state', x: view.t, y: view.truth, colour: tk.muted, area: 0.15, width: 1 },
            { name: 'smoothed P(loaded | all rolls)', x: view.t, y: view.smoothed, colour: tk.tab0 },
            ...(showFiltered
              ? [
                  {
                    name: 'filtered P(loaded | past)',
                    x: view.t,
                    y: view.filtered,
                    colour: tk.tab2,
                    dash: 'dashed' as const,
                  },
                ]
              : []),
            { name: 'Viterbi path', x: view.t, y: view.lifted, colour: tk.tab1, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'roll number', limits: [1, n] },
          y: { label: 'p(loaded die)', limits: [0, 1.1] },
        },
      ),
    [view, showFiltered, n, tk],
  )

  const sixesCount = obs.filter((o) => o === 5).length / obs.length
  const loadedCount = view.truth.filter((s) => s === 1).length / view.truth.length

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Forward–backward smoothing and Viterbi decoding on the dishonest casino"
      purpose="Forward–backward gives the full posterior probability of the loaded die given all rolls, while Viterbi recovers the globally most probable state trajectory. Both reveal secret die switches hidden by noisy outcomes."
      controls={
        <>
          <NumberField
            label="Roll count n"
            value={n}
            onChange={setN}
            min={50}
            max={400}
            step={25}
            integer
            ladder={[100, 200, 300]}
          />
          <NumberField
            label="Random seed"
            value={seed}
            onChange={setSeed}
            min={1}
            max={50}
            integer
            ladder={[1, 2, 7, 13]}
          />
          <Select
            width="auto"
            label="Inference"
            options={INFERENCE}
            value={showFiltered ? 'both' : 'smoothed'}
            onChange={(v) => setShowFiltered(v === 'both')}
          />
        </>
      }
      readouts={[
        { label: 'log p(rolls)', value: formatNumber(fb.logLikelihood) },
        { label: 'Posterior accuracy', value: formatNumber(accuracy(view.smoothed.map((p) => (p > 0.5 ? 1 : 0)))) },
        { label: 'Viterbi accuracy', value: formatNumber(accuracy(view.path)) },
        { label: 'Fraction sixes', value: formatNumber(sixesCount) },
        { label: 'Fraction loaded', value: formatNumber(loadedCount) },
      ]}
      caption="Top: observed dice faces (1 to 6). Bottom: the shaded grey area marks the rolls made with the loaded die; the solid blue curve is the smoothed posterior $P(\text{loaded} \mid \text{all rolls})$; the dashed orange line is the Viterbi maximum-probability path. Choosing both under Inference adds the filtered posterior $P(\text{loaded} \mid \text{past})$ (dashed green)."
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 200} narrowAspect={2.4} build={buildFaces} />
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.7} build={buildPosterior} />
      </div>
    </FigureFrame>
  )
}
