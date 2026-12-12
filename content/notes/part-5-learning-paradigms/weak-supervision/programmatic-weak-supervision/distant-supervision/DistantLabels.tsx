import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { type BagMode, distantSupervisionStudy } from '../_shared/distant-supervision'

const MODES: { value: BagMode; label: string }[] = [
  { value: 'instance', label: 'mi-SVM: relabel sentences by the margin' },
  { value: 'bag', label: 'MI-SVM: one witness sentence per pair' },
]
const METRICS = ['precision', 'recall', 'accuracy']
const LIMIT: [number, number] = [-3, 4.5]

/** Paired bin edges for bars of width w centred at offset o from each metric's position. */
const bars = (o: number, w: number) => METRICS.flatMap((_, k) => [k + o - w / 2, k + o + w / 2])

export function DistantLabels() {
  const t = useTokens()
  const { values, set } = useParams({
    related: 20,
    unrelated: 20,
    sentences: 4,
    expression: 0.5,
    missing: 0,
    mode: 'instance' as BagMode,
    seed: 1,
  })
  const { related, unrelated, sentences, expression, missing, mode, seed } = values

  const r = useMemo(
    () => distantSupervisionStudy({ related, unrelated, sentences, expression, missing, seed }, mode),
    [related, unrelated, sentences, expression, missing, seed, mode],
  )

  const buildScatter = useCallback(
    (fig: Figure) => {
      const { x, truth, distant } = r.train
      const pick = (keep: (i: number) => boolean) => {
        const rows = x.flatMap((_, i) => (keep(i) ? [i] : []))
        return { x: rows.map((i) => x[i][0]), y: rows.map((i) => x[i][1]) }
      }
      const right1 = pick((i) => distant[i] === 1 && truth[i] === 1)
      const right0 = pick((i) => distant[i] === 0 && truth[i] === 0)
      const wrong = pick((i) => distant[i] !== truth[i])
      const sets = [
        { name: 'labelled born in, right', ...right1, colour: t.tab0, size: 6 },
        { name: 'labelled no relation, right', ...right0, colour: t.tab1, size: 6 },
        { name: 'distant label wrong', ...wrong, colour: t.fg, size: 7, symbol: 'diamond' as const },
      ].filter((s) => s.x.length > 0)
      const edges = [
        { name: 'sentence-level boundary', ...r.boundaries.sentence, colour: t.tab2, width: 2 },
        { name: 'bag-level boundary', ...r.boundaries.bag, colour: t.tab3, width: 2 },
      ].filter((l) => l.x.length > 0)
      return cartesian([points(sets), ...(edges.length > 0 ? [lines(edges)] : [])], {
        figure: fig,
        aspect: 'equal',
        x: { label: 'encoder feature 1', limits: LIMIT },
        y: { label: 'encoder feature 2', limits: LIMIT },
      })
    },
    [r, t],
  )

  const buildBars = useCallback(
    (fig: Figure) => {
      const q = r.quality
      const series = [
        { name: 'distant labels', o: -0.28, v: q.distant, colour: t.tab5 },
        { name: 'sentence-level learner', o: 0, v: q.sentence, colour: t.tab2 },
        { name: 'bag-level learner', o: 0.28, v: q.bag, colour: t.tab3 },
      ]
      return cartesian(
        series.map((s) =>
          histogram(
            METRICS.map((_, k) => k + s.o),
            {
              bins: bars(s.o, 0.26),
              weights: [s.v.precision, s.v.recall, s.v.accuracy].map((v) => (Number.isFinite(v) ? v : 0)),
              name: s.name,
              colour: s.colour,
              opacity: 1,
            },
          ),
        ),
        {
          figure: fig,
          x: {
            limits: [-0.5, METRICS.length - 0.5],
            ticks: { interval: 1 },
            format: (v: number) => (Number.isInteger(v) ? (METRICS[v] ?? '') : ''),
          },
          y: { label: 'training sentences', limits: [0, 1] },
        },
      )
    },
    [r, t],
  )

  const pct = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toFixed(2))) : 'n/a')

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Distant labels, and what sentence-level and bag-level learners make of them"
      caption="A toy knowledge base with one relation, born in, aligned with a toy corpus. Each point is a sentence that mentions a (person, city) pair, placed in a two-dimensional stand-in for a sentence encoder's space. A sentence of a related pair expresses the relation with the chosen probability (upper right cluster); otherwise it only mentions the pair (cluster at the origin). Distant supervision labels every sentence of a pair the knowledge base links as born in; diamonds mark the sentences whose distant label is wrong. The sentence-level learner is logistic regression fitted to the distant labels as if they were clean. The bag-level learner is the engine's multiple-instance SVM over the same logistic base, with each pair's sentences as one bag: a linked pair must have at least one positive sentence, an unlinked pair none. The bars score each labeller's labels of the training sentences against the truth. Fewer unrelated pairs, or a lower expression rate, pull the sentence-level boundary into the mention cluster; the bag-level learner keeps its precision and gives up recall."
      controls={
        <>
          <NumberField
            label="expression rate"
            value={expression}
            onChange={(v) => set({ expression: v })}
            min={0.05}
            max={1}
            step={0.05}
          />
          <NumberField
            label="related pairs"
            value={related}
            onChange={(v) => set({ related: v })}
            min={2}
            max={60}
            step={1}
            integer
            ladder={[10, 20, 40]}
          />
          <NumberField
            label="unrelated pairs"
            value={unrelated}
            onChange={(v) => set({ unrelated: v })}
            min={2}
            max={80}
            step={1}
            integer
            ladder={[10, 20, 60]}
          />
          <NumberField
            label="sentences per pair"
            value={sentences}
            onChange={(v) => set({ sentences: v })}
            min={1}
            max={12}
            step={1}
            integer
          />
          <NumberField
            label="facts missing from the base"
            value={missing}
            onChange={(v) => set({ missing: v })}
            min={0}
            max={0.9}
            step={0.05}
          />
          <Select label="bag-level learner" value={mode} options={MODES} onChange={(v) => set({ mode: v })} />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={50} step={1} integer />
        </>
      }
      readouts={[
        { label: 'distant label precision', value: pct(r.quality.distant.precision) },
        {
          label: 'sentence-level precision / recall',
          value: `${pct(r.quality.sentence.precision)} / ${pct(r.quality.sentence.recall)}`,
        },
        {
          label: 'bag-level precision / recall',
          value: `${pct(r.quality.bag.precision)} / ${pct(r.quality.bag.recall)}`,
        },
        { label: 'fresh corpus accuracy, sentence / bag', value: `${pct(r.test.sentence)} / ${pct(r.test.bag)}` },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildScatter} />
        <ResponsiveChart className="min-w-0" aspect={1} build={buildBars} />
      </div>
    </FigureFrame>
  )
}
