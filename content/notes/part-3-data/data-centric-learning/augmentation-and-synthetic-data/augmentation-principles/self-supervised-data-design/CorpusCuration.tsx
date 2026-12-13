import { useCallback, useMemo, useState } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useJob,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import {
  BURST_ROWS,
  CONCEPTS,
  conceptCentres,
  type Curation,
  type CurationInput,
  type CurationResult,
  HEAD,
  LABELS_PER_CONCEPT,
  LEVEL_ONE,
  LEVEL_TWO,
  RADIUS,
} from '../_shared/ssl-corpus-curation'

const RULES: { value: Curation; label: string }[] = [
  { value: 'random', label: 'uniform random subset' },
  { value: 'kmeans', label: `k-means (${LEVEL_ONE} clusters), even per cluster` },
  { value: 'hierarchical', label: `hierarchical k-means (${LEVEL_ONE}, then ${LEVEL_TWO})` },
  { value: 'oracle', label: 'even per true concept (oracle)' },
]

const LABEL_RADIUS = 9.4
const conceptIds = Array.from({ length: CONCEPTS }, (_, k) => k)

/** The last finished result, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * A long-tailed unlabelled pool, a curation rule that picks the pretraining subset, and a prototype layer pretrained
 * on it: balanced subsets give the tail concepts prototypes of their own.
 */
export function CorpusCuration() {
  const t = useTokens()
  const { values, set } = useParams({
    alpha: 1.5,
    burst: false as boolean,
    budget: 200,
    prototypes: 10,
    method: 'hierarchical' as Curation,
    repeats: 10,
    seed: 1,
  })
  const { alpha, burst, budget, prototypes, method, repeats, seed } = values

  const stages = useMemo(
    () => [
      contentStage<undefined, CurationResult>({
        name: 'curating, pretraining and probing',
        module: 'augmentation-principles/_shared/ssl-corpus-curation',
        fn: 'sslCorpusCuration',
        input: (): CurationInput => ({ alpha, burst, budget, prototypes, method, repeats, seed }),
      }),
    ],
    [alpha, burst, budget, prototypes, method, repeats, seed],
  )
  const job = useJob<CurationResult>({ stages, inputs: [alpha, burst, budget, prototypes, method, repeats, seed] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const made = run?.input
  const stale =
    made === undefined ||
    made.alpha !== alpha ||
    made.burst !== burst ||
    made.budget !== budget ||
    made.prototypes !== prototypes ||
    made.method !== method ||
    made.repeats !== repeats ||
    made.seed !== seed
  const opacity = stale ? 0.4 : 1

  const buildPool = useCallback(
    (fig: Figure) => {
      const centres = conceptCentres()
      const chosenX = run ? run.chosen.map((i) => run.poolX[i] ?? 0) : []
      const chosenY = run ? run.chosen.map((i) => run.poolY[i] ?? 0) : []
      return cartesian(
        [
          ...(run
            ? [
                points([
                  { name: 'unlabelled pool', x: run.poolX, y: run.poolY, colour: t.muted, size: 2.5, opacity: 0.5 },
                ]),
              ]
            : []),
          ...(chosenX.length > 0
            ? [points([{ name: 'pretraining subset', x: chosenX, y: chosenY, colour: t.tab0, size: 4, opacity }])]
            : []),
          ...(run && run.prototypeX.length > 0
            ? [
                points([
                  {
                    name: 'prototypes',
                    x: run.prototypeX,
                    y: run.prototypeY,
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 10,
                    opacity,
                  },
                ]),
              ]
            : []),
          points([
            {
              name: 'concept',
              x: centres.map((c) => (c[0] ?? 0) * (LABEL_RADIUS / RADIUS)),
              y: centres.map((c) => (c[1] ?? 0) * (LABEL_RADIUS / RADIUS)),
              labels: conceptIds.map(String),
              labelPosition: 'inside',
              symbol: 'none',
              colour: t.fg,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'pool, subset and prototypes (first run)',
          aspect: 'equal',
          legend: false,
          x: { limits: [-10.5, 10.5], label: 'feature 1' },
          y: { limits: [-10.5, 10.5], label: 'feature 2' },
        },
      )
    },
    [run, opacity, t],
  )

  const buildShares = useCallback(
    (fig: Figure) => {
      const total = run ? run.poolCounts.reduce((s, v) => s + v, 0) : 0
      const expected = run ? run.poolCounts.map((c) => (budget * c) / Math.max(1, total)) : []
      return cartesian(
        [
          ...(run
            ? [
                histogram(
                  conceptIds.map((k) => k - 0.2),
                  {
                    bins: conceptIds.flatMap((k) => [k - 0.4, k]),
                    weights: expected,
                    name: 'random (expected)',
                    colour: t.muted,
                  },
                ),
                histogram(
                  conceptIds.map((k) => k + 0.2),
                  {
                    bins: conceptIds.flatMap((k) => [k, k + 0.4]),
                    weights: run.scores.share,
                    name: 'curated (mean)',
                    colour: t.tab0,
                    opacity,
                  },
                ),
              ]
            : []),
          lines([
            {
              name: 'even split',
              x: [-0.6, CONCEPTS - 0.4],
              y: [budget / CONCEPTS, budget / CONCEPTS],
              colour: t.fg,
              dash: 'dashed',
              width: 1,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'rows per concept in the subset',
          legend: false,
          x: {
            label: `concept (0 to ${HEAD - 1} head, ${HEAD} to ${CONCEPTS - 1} tail)`,
            limits: [-0.6, CONCEPTS - 0.4],
          },
          y: { label: 'rows', limits: [0, Math.max(budget / 2, ...expected, ...(run?.scores.share ?? [0])) * 1.08] },
        },
      )
    },
    [run, budget, opacity, t],
  )

  const s = run?.scores
  const r = run?.random
  const show = (v: number | undefined, digits = 2) =>
    v === undefined ? (job.phase === 'error' ? 'failed' : '…') : formatNumber(Number(v.toFixed(digits)))

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Curating the pretraining corpus"
      caption={`An unlabelled pool of ${CONCEPTS} concepts on a ring, each a Gaussian blob of standard deviation 1, with concept $k$ holding $\\mathrm{round}(600 (k + 1)^{-\\alpha})$ rows. A curation rule picks a pretraining subset of the given budget. A prototype layer (k-means with the given number of prototypes, the uniform-cluster objective of SwAV and DINO) is pretrained on the subset. Each prototype then takes the majority concept of ${LABELS_PER_CONCEPT} labelled rows per concept, and the probe classifies a balanced test set by nearest prototype. Left: the pool in grey, the first run's subset in colour and its prototypes as ink diamonds. Scores are means over the repeats; the right panel compares the subset's rows per concept (blue, mean over the repeats) with what a random subset takes in expectation (grey) and with an even split (dashed). At $\\alpha = 1.5$ a random subset of 200 rows spends half its budget on concept 0, the prototypes crowd the head, and neighbouring tail concepts share prototypes. Hierarchical k-means, which needs no labels, brings the subset close to an even split and lifts the tail recall. The duplicate burst adds ${BURST_ROWS} near-copies of one point to concept 7: a random subset then spends a fifth of its budget on them, while the cluster-based rules cap them.`}
      controls={
        <>
          <Select label="curation rule" value={method} options={RULES} onChange={(v) => set({ method: v })} />
          <NumberField
            label="power-law exponent $\alpha$"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0}
            max={2.5}
            step={0.25}
            ladder={[0, 1, 1.5, 2]}
          />
          <Toggle label={`duplicate burst (${BURST_ROWS} copies)`} value={burst} onChange={(v) => set({ burst: v })} />
          <NumberField
            label="subset budget (rows)"
            value={budget}
            onChange={(v) => set({ budget: v })}
            min={50}
            max={800}
            integer
            ladder={[100, 200, 400]}
          />
          <NumberField
            label="prototypes"
            value={prototypes}
            onChange={(v) => set({ prototypes: v })}
            min={2}
            max={30}
            integer
            ladder={[5, 10, 20]}
          />
          <NumberField
            label="repeats"
            value={repeats}
            onChange={(v) => set({ repeats: v })}
            min={1}
            max={30}
            integer
            ladder={[1, 10, 20]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} integer />
        </>
      }
      readouts={[
        {
          label: 'effective concepts in subset',
          value: `${show(s?.effectiveConcepts)} (random ${show(r?.effectiveConcepts)})`,
        },
        { label: 'concepts with a prototype', value: `${show(s?.covered, 1)} of ${CONCEPTS}` },
        { label: 'balanced probe accuracy', value: `${show(s?.balanced, 3)} (random ${show(r?.balanced, 3)})` },
        { label: 'tail recall', value: `${show(s?.tail, 3)} (random ${show(r?.tail, 3)})` },
      ]}
    >
      <div className="grid gap-3 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildPool} />
        <ResponsiveChart className="min-w-0" square build={buildShares} />
      </div>
    </FigureFrame>
  )
}
