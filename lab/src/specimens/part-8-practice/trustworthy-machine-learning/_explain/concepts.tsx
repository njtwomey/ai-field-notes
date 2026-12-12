/**
 * Concept activation vectors (omai-engine/explain's `tcav`): an MLP trained on 8 × 8 images built from three concepts
 * (stripes, a corner dot, a vertical bar) with the label given by a rule over them. For each concept a linear probe on
 * a hidden layer's activations separates its examples from random images (`conceptActivationVector`); the TCAV score
 * of class 1 is the share of its images whose logit rises along that direction (`directionalDerivatives`), tested
 * against random-against-random directions.
 */
import { useCallback, useMemo, useState } from 'react'
import { cartesian, heatmap, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Choice,
  ControlPanel,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
} from 'omai-render/react'
import { conceptActivationVector, directionalDerivatives, tcav, type TcavResult } from 'omai-engine/explain'
import { slot } from '@lab/kit/plot/data'
import { CONCEPTS, conceptImages, type Concept, type ConceptRule } from './concept-images'
import { fmt, imageRows, useTrainedMlp } from './mlp'
import { MlpTrainRow } from './mlp-controls'
import { mlpModel, mlpRows, type MlpSetup } from './network'

type Setup = { rule: ConceptRule; n: number; noise: number; seed: number; width: number; steps: number }
const SHOWN: (Concept | 'random')[] = [...CONCEPTS, 'random']
const RULES: readonly { value: ConceptRule; label: string }[] = [
  { value: 'stripes', label: 'class 1 ⇔ stripes' },
  { value: 'dot', label: 'class 1 ⇔ corner dot' },
  { value: 'stripes-or-dot', label: 'class 1 ⇔ stripes or dot' },
  { value: 'stripes-and-dot', label: 'class 1 ⇔ stripes and dot' },
]
type Result = TcavResult & { sd: number; significant: boolean; sensitivity: number }

export function ConceptsShowcase() {
  const t = useTokens()
  const { values, set } = useParams({
    rule: 'stripes' as ConceptRule,
    n: 1000,
    noise: 0.3,
    seed: 0,
    width: 16,
    steps: 600,
    layer: 1,
    randoms: 8,
    examples: 40,
  })
  const current: Setup = {
    rule: values.rule,
    n: values.n,
    noise: values.noise,
    seed: values.seed,
    width: values.width,
    steps: values.steps,
  }
  const [trained, setTrained] = useState<Setup | null>(null)
  const stale = trained !== null && JSON.stringify(trained) !== JSON.stringify(current)
  const shown = trained ?? current
  const setup = useMemo(
    (): MlpSetup | null =>
      trained && {
        data: conceptImages(trained.seed, 'train', { n: trained.n, rule: trained.rule, noise: trained.noise }),
        inputs: 64,
        width: trained.width,
        depth: 2,
        activation: 'tanh',
        steps: trained.steps,
        rate: 0.01,
        l2: 1e-3,
        seed: trained.seed,
      },
    [trained],
  )
  const mlp = useTrainedMlp(setup)
  const net = mlp.net
  const { layer, randoms, examples } = values
  const sets = useMemo(() => {
    const noise = shown.noise
    const concept = Object.fromEntries(
      CONCEPTS.map((c) => [c, conceptImages(0, `concept-${c}`, { n: examples, noise, always: c }).x]),
    ) as Record<Concept, number[][]>
    const random = Array.from({ length: randoms }, (_, k) => conceptImages(0, `random-${k}`, { n: examples, noise }).x)
    const test = conceptImages(shown.seed, 'test', { n: 400, rule: shown.rule, noise })
    const positives = test.x.filter((_, i) => test.y[i] === 1).slice(0, 150)
    return { concept, random, positives }
  }, [shown.noise, shown.seed, shown.rule, randoms, examples])
  const result = useMemo(() => {
    if (!net || sets.positives.length === 0) return null
    const act = (X: number[][]) => mlpRows(net, X, { to: layer })
    const head = mlpModel(net, layer)
    const classActs = act(sets.positives)
    const randomActs = sets.random.map(act)
    return Object.fromEntries(
      CONCEPTS.map((c) => {
        const conceptActs = act(sets.concept[c])
        const r = tcav(head, classActs, conceptActs, randomActs, { l2: 0.01 })
        const sd = Math.sqrt(r.scores.reduce((s, v) => s + (v - r.mean) ** 2, 0) / Math.max(1, r.scores.length - 1))
        // The mean directional derivative over the CAVs: how far the logit moves along the concept.
        const dd = randomActs.flatMap((ra) =>
          directionalDerivatives(head, classActs, conceptActivationVector(conceptActs, ra, { l2: 0.01 }).vector),
        )
        const sensitivity = dd.reduce((s, v) => s + v, 0) / Math.max(1, dd.length)
        return [c, { ...r, sd, significant: r.pValue < 0.05, sensitivity }]
      }),
    ) as Record<Concept, Result>
  }, [net, sets, layer])
  const r = result

  const thumb = useCallback(
    (c: Concept | 'random') => (c === 'random' ? sets.random[0] : sets.concept[c])[0] ?? new Array<number>(64).fill(0),
    [sets],
  )
  const thumbBuilders = useMemo(
    () =>
      new Map(
        SHOWN.map((c) => [
          c,
          (fig: Figure) =>
            cartesian(
              [
                heatmap(imageRows(thumb(c), 8, 8), {
                  x: Array.from({ length: 8 }, (_, k) => k),
                  y: Array.from({ length: 8 }, (_, k) => k),
                  smooth: 'cells',
                  ramp: 'greys',
                  colourBar: false,
                  label: 'pixel',
                }),
              ],
              {
                figure: fig,
                title: c === 'random' ? 'a random image' : `${c} set`,
                aspect: 'equal',
                legend: false,
                x: { limits: [-0.5, 7.5], show: false },
                y: { limits: [-0.5, 7.5], show: false },
              },
            ),
        ]),
      ),
    [thumb],
  )
  const jitter = (k: number, j: number, count: number) => k + 1 + (count > 1 ? (j / (count - 1) - 0.5) * 0.3 : 0)
  const buildScores = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(r
            ? [
                histogram([1, 2, 3], {
                  bins: [0.6, 1.4, 1.6, 2.4, 2.6, 3.4],
                  weights: CONCEPTS.map((c) => r[c].mean),
                  colour: slot(t, 2),
                  opacity: 0.5,
                  name: 'mean TCAV score',
                }),
                points([
                  {
                    name: 'random-against-random',
                    x: CONCEPTS.flatMap((c, k) =>
                      r[c].randomScores.map((_, j) => jitter(k, j, r[c].randomScores.length) + 0.06),
                    ),
                    y: CONCEPTS.flatMap((c) => [...r[c].randomScores]),
                    colour: t.muted,
                    size: 6,
                  },
                  {
                    name: 'concept against each random set',
                    x: CONCEPTS.flatMap((c, k) => r[c].scores.map((_, j) => jitter(k, j, r[c].scores.length))),
                    y: CONCEPTS.flatMap((c) => [...r[c].scores]),
                    colour: slot(t, 2),
                    size: 7,
                  },
                ]),
              ]
            : []),
          lines([{ x: [0.4, 3.6], y: [0.5, 0.5], colour: t.muted, dash: 'dashed', width: 1 }]),
        ],
        {
          figure: fig,
          x: {
            label: 'concept',
            limits: [0.4, 3.6],
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? (CONCEPTS[v - 1] ?? '') : ''),
          },
          y: { label: 'TCAV score of class 1', limits: [0, 1] },
        },
      ),
    [r, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Does class 1 depend on a concept? TCAV"
      purpose="A concept activation vector points from random images towards a concept's images in a hidden layer; class 1's TCAV score is the share of its images whose logit increases along it. A concept the label depends on scores near 1 (or 0 if it lowers the logit) consistently across random sets, while one it ignores scores like random directions do."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data and model" columns={3}>
            <Select label="label rule" value={values.rule} options={RULES} onChange={(v) => set({ rule: v })} />
            <NumberField
              label="training images"
              value={values.n}
              onChange={(v) => set({ n: v })}
              min={100}
              max={10000}
              step={100}
              integer
              ladder={[500, 1000, 3000]}
            />
            <NumberField
              label="noise sd"
              value={values.noise}
              onChange={(v) => set({ noise: v })}
              min={0.05}
              max={1}
              step={0.05}
            />
            <NumberField
              label="seed"
              value={values.seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={20}
              step={1}
              integer
            />
            <NumberField
              label="hidden units per layer"
              value={values.width}
              onChange={(v) => set({ width: v })}
              min={2}
              max={64}
              step={1}
              integer
              ladder={[8, 16, 32]}
            />
            <NumberField
              label="Adam steps"
              value={values.steps}
              onChange={(v) => set({ steps: v })}
              min={1}
              max={5000}
              step={50}
              integer
              ladder={[300, 600, 1500]}
            />
          </ControlPanel>
          <ControlPanel title="2 · TCAV" columns={3}>
            <Choice
              label="layer"
              value={layer}
              options={[
                { value: 1, label: 'hidden layer 1' },
                { value: 2, label: 'hidden layer 2' },
              ]}
              onChange={(v) => set({ layer: v })}
            />
            <NumberField
              label="random sets"
              value={randoms}
              onChange={(v) => set({ randoms: v })}
              min={2}
              max={40}
              step={1}
              integer
              ladder={[4, 8, 20]}
            />
            <NumberField
              label="examples per set"
              value={examples}
              onChange={(v) => set({ examples: v })}
              min={5}
              max={500}
              step={5}
              integer
              ladder={[20, 40, 100]}
            />
          </ControlPanel>
          <MlpTrainRow trained={trained !== null} stale={stale} mlp={mlp} onTrain={() => setTrained({ ...current })} />
        </div>
      }
      readouts={CONCEPTS.map((c) => ({
        label: `${c}: TCAV mean ± sd · p · probe accuracy · mean directional derivative`,
        value: r
          ? `${fmt(r[c].mean, 2)} ± ${fmt(r[c].sd, 2)} · p = ${fmt(r[c].pValue, 2)}${r[c].significant ? ' (significant)' : ''} · ${fmt(r[c].accuracies.reduce((a, b) => a + b, 0) / r[c].accuracies.length, 2)} · ${fmt(r[c].sensitivity, 2)}`
          : '—',
      }))}
      caption={`Data: ${shown.n} noisy 8 × 8 images (seeded), each holding horizontal stripes, a corner dot and a vertical bar independently with probability ½; the label rule says which make class 1 (the bar never matters). Press Train to fit a 64 → ${shown.width} → ${shown.width} → 1 tanh MLP by Adam in the worker; the player steps through its checkpoints. Top: one example of each concept's set (every image holds the concept, the other concepts at random) and a random image (drawn like the training images), so a concept set differs from a random set only by its concept. For each concept, a CAV is fitted (L2 logistic regression on the chosen layer's activations) against each of ${randoms} random sets of ${examples} images; the score is the share of up to 150 class-1 test images whose logit's gradient with respect to the activations points along the CAV. Bottom: each concept's mean score (bar), its score per random set (coloured points) and the scores of random-against-random CAVs (grey points), the null; Welch's t-test compares them at level 0.05. Change the rule and watch the scores follow it. The score counts only signs: a concept the network barely responds to can still score 0 or 1 when the sign of its tiny effect is the same for every image, and then the t-test calls it significant; the last readout, the mean directional derivative, shows how much the logit actually moves along each CAV. At hidden layer 2 the rest of the network is linear, so every image has the same gradient and every score is 0 or 1: TCAV needs a layer with nonlinearity above it.`}
    >
      <div className="flex w-full flex-col gap-3">
        <div className="grid w-full max-w-xl grid-cols-4 gap-2">
          {SHOWN.map((c) => (
            <ResponsiveChart key={c} aspect={1} build={thumbBuilders.get(c) ?? buildScores} />
          ))}
        </div>
        <ResponsiveChart aspect={720 / 280} build={buildScores} />
      </div>
    </FigureFrame>
  )
}
