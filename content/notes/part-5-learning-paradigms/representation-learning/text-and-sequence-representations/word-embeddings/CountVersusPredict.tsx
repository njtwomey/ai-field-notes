import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useJob, useParams, useTokens } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { PLANTED_TOPICS } from '../_shared/corpora'
import type { MethodReadout, WordVectorsInput, WordVectorsResult } from '../_shared/word-vectors.stage'

/** The noun forms in the order the stage returns them: singular then plural of each noun, topic by topic. */
const FORMS = PLANTED_TOPICS.flatMap((t, ti) =>
  t.nouns.flatMap((n, ni) => [
    { word: n.singular, topic: ti, noun: ti * 5 + ni, plural: false },
    { word: n.plural, topic: ti, noun: ti * 5 + ni, plural: true },
  ]),
)

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** Layers of one embedding: a thin segment from each singular to its plural, the nouns by topic, and their labels. */
function nounLayers(plane: number[][], t: Tokens, labelled: boolean, faded: boolean) {
  const colours = [t.tab0, t.tab1, t.tab2]
  const sx: number[] = []
  const sy: number[] = []
  for (let i = 0; i + 1 < plane.length; i += 2) sx.push(plane[i][0], plane[i + 1][0], Number.NaN)
  for (let i = 0; i + 1 < plane.length; i += 2) sy.push(plane[i][1], plane[i + 1][1], Number.NaN)
  const sets = PLANTED_TOPICS.flatMap((topic, ti) =>
    [false, true].map((plural) => {
      const idx = FORMS.map((f, i) => (f.topic === ti && f.plural === plural ? i : -1)).filter((i) => i >= 0)
      return {
        name: `${topic.name}, ${plural ? 'plural' : 'singular'}`,
        x: idx.map((i) => plane[i][0]),
        y: idx.map((i) => plane[i][1]),
        colour: colours[ti],
        symbol: plural ? 'triangle' : 'circle',
        size: 9,
        opacity: faded ? 0.4 : 1,
      }
    }),
  )
  return [
    lines([{ x: sx, y: sy, colour: t.muted, width: 1 }]),
    points([
      ...sets,
      ...(labelled
        ? [
            {
              x: plane.map((p) => p[0]),
              y: plane.map((p) => p[1]),
              labels: FORMS.map((f) => f.word),
              labelSize: 10,
              labelPosition: 'right' as const,
              symbol: 'none',
            },
          ]
        : []),
    ]),
  ]
}

/**
 * The same planted corpus embedded two ways: the SVD of the shifted positive PMI matrix, and skip-gram with negative
 * sampling trained in the worker. Below, skip-gram's dot products against the shifted PMI its optimum predicts.
 */
export function CountVersusPredict() {
  const t = useTokens()
  const { values, set } = useParams({
    window: 6,
    dimension: 10,
    negatives: 5,
    epochs: 20,
    seed: 1,
    labelled: true as boolean,
  })
  const { dimension, negatives, epochs, seed, labelled } = values
  const contextWindow = values.window

  const stages = useMemo(() => {
    const input: WordVectorsInput = { window: contextWindow, dimension, negatives, epochs, seed }
    return [
      contentStage<undefined, WordVectorsResult>({
        name: 'counting pairs and training skip-gram',
        module: 'text-and-sequence-representations/_shared/word-vectors',
        fn: 'wordVectors',
        input: () => input,
      }),
    ]
  }, [contextWindow, dimension, negatives, epochs, seed])
  const job = useJob<WordVectorsResult>({ stages, inputs: [contextWindow, dimension, negatives, epochs, seed] })
  const result = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const fit = useMemo(() => {
    if (!result || result.dots.length < 2) return undefined
    const n = result.dots.length
    const mx = result.shiftedPmi.reduce((a, b) => a + b, 0) / n
    const my = result.dots.reduce((a, b) => a + b, 0) / n
    let sxy = 0
    let sxx = 0
    let syy = 0
    for (let i = 0; i < n; i++) {
      sxy += (result.shiftedPmi[i] - mx) * (result.dots[i] - my)
      sxx += (result.shiftedPmi[i] - mx) ** 2
      syy += (result.dots[i] - my) ** 2
    }
    const lo = Math.min(...result.shiftedPmi, ...result.dots)
    const hi = Math.max(...result.shiftedPmi, ...result.dots)
    return { r: sxy / Math.sqrt(sxx * syy), lo, hi }
  }, [result])

  const panel = useCallback(
    (readout: MethodReadout | undefined, title: string) => (fig: Figure) =>
      cartesian(readout ? nounLayers(readout.plane, t, labelled, stale) : [], {
        figure: fig,
        title,
        aspect: 'equal',
        legend: false,
        x: { label: 'PC 1' },
        y: { label: 'PC 2' },
      }),
    [t, labelled, stale],
  )
  const buildPpmi = useMemo(
    () => panel(result?.ppmi, `SVD of PPMI shifted by log ${negatives}`),
    [panel, result, negatives],
  )
  const buildSgns = useMemo(() => panel(result?.sgns, `skip-gram, ${negatives} negatives`), [panel, result, negatives])
  const buildFit = useCallback(
    (fig: Figure) =>
      cartesian(
        result && fit
          ? [
              lines([{ x: [fit.lo, fit.hi], y: [fit.lo, fit.hi], colour: t.muted, width: 1, dash: 'dashed' }]),
              points([
                {
                  name: 'noun-context pairs',
                  x: result.shiftedPmi,
                  y: result.dots,
                  colour: t.tab0,
                  size: 5,
                  opacity: stale ? 0.3 : 0.7,
                },
              ]),
            ]
          : [],
        {
          figure: fig,
          title: 'skip-gram dot product against its predicted optimum',
          legend: false,
          x: { label: '$\\mathrm{PMI}(w, c) - \\log k$' },
          y: { label: '$u_c \\cdot v_w$ after training' },
        },
      ),
    [result, fit, t, stale],
  )

  const show = (v: number | undefined) =>
    v === undefined || !Number.isFinite(v) ? '—' : formatNumber(v, { digits: 2 })
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Counting against predicting"
      caption={`A planted corpus of 1,500 short sentences (about 10,000 tokens) about 15 nouns in three topics (blue animals, orange tools, green foods). Each noun appears as a singular (circle) or a plural (triangle) with an agreeing number word, its own cue word ("bark" for dog and dogs) and two context words of its topic; a grey segment joins each singular to its plural. Top: the noun vectors of the rank-${dimension} SVD of the PPMI matrix shifted by $\\log ${negatives}$, and of skip-gram with ${negatives} negatives after ${epochs} epochs, each in its first two principal components. Bottom: one point per noun-context pair seen together; the dashed line is where skip-gram's dot product equals the shifted PMI that its optimum predicts. Analogy questions are all ${result?.questions ?? 210} singular-to-plural pairs between two different nouns, answered over the whole vocabulary; the "b only" baseline answers each with the plural nearest to $b$ and ignores $a$ and $a'$.${stale ? ` (Training: ${Math.round(100 * job.progress)}%.)` : ''}${job.phase === 'error' ? ` (Training failed: ${String(job.error)}.)` : ''}`}
      controls={
        <>
          <NumberField
            label="window $L$"
            value={contextWindow}
            onChange={(v) => set({ window: v })}
            min={1}
            max={6}
            integer
            ladder={[1, 2, 3, 6]}
          />
          <NumberField
            label="dimension $d$"
            value={dimension}
            onChange={(v) => set({ dimension: v })}
            min={2}
            max={30}
            integer
            ladder={[2, 4, 10, 20, 30]}
          />
          <NumberField
            label="negatives $k$ (shift $\log k$)"
            value={negatives}
            onChange={(v) => set({ negatives: v })}
            min={1}
            max={15}
            integer
            ladder={[1, 2, 5, 10, 15]}
          />
          <NumberField
            label="skip-gram epochs"
            value={epochs}
            onChange={(v) => set({ epochs: v })}
            min={1}
            max={60}
            integer
            ladder={[5, 10, 20, 40]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
          <Toggle label="word labels" value={labelled} onChange={(v) => set({ labelled: v })} />
        </>
      }
      readouts={[
        {
          label: 'topic purity of 4 neighbours: PPMI-SVD · skip-gram',
          value: `${show(result?.ppmi.purity)} · ${show(result?.sgns.purity)}`,
        },
        {
          label: 'analogies solved: PPMI-SVD · skip-gram',
          value: `${show(result?.ppmi.analogy)} · ${show(result?.sgns.analogy)}`,
        },
        {
          label: '"$b$ only" baseline: PPMI-SVD · skip-gram',
          value: `${show(result?.ppmi.baseline)} · ${show(result?.sgns.baseline)}`,
        },
        { label: 'correlation of dot product with shifted PMI', value: show(fit?.r) },
      ]}
    >
      <div className="flex flex-col gap-4">
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <ResponsiveChart className="min-w-0" square build={buildPpmi} />
          <ResponsiveChart className="min-w-0" square build={buildSgns} />
        </div>
        <ResponsiveChart aspect={720 / 280} build={buildFit} />
      </div>
    </FigureFrame>
  )
}
