/**
 * LDA on Griffiths and Steyvers' bars corpus by collapsed variational Bayes (CVB0, omai-engine/probprog
 * `collapsedMixtureAlgorithm`, composed in ./bars): sweep by sweep the estimated topics turn into the bars.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  usePlayback,
  useTokens,
  type ReadoutItem,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { slot } from '@lab/kit/plot/data'
import { BARS, barsCorpus, K, ldaRun, type LdaRun } from './bars'

const SWEEPS = 150

/** Topics side by side as 3 × 3 images, separated by empty columns: a 3 × (4K − 1) grid. */
function mosaic(topics: readonly (readonly number[])[]): number[][] {
  return [0, 1, 2].map((r) =>
    topics.flatMap((t, k) => [
      ...[0, 1, 2].map((c) => t[r * 3 + c] ?? Number.NaN),
      ...(k < topics.length - 1 ? [Number.NaN] : []),
    ]),
  )
}
const TRUE_MOSAIC = mosaic(BARS)
const COLS = Array.from({ length: 4 * K - 1 }, (_, i) => i)
const ROWS = [0, 1, 2]

/** One mosaic of topics as a heatmap of word probabilities. */
function useMosaic(z: number[][], title: string) {
  return useCallback(
    (fig: Figure) =>
      cartesian(
        [heatmap(z, { x: COLS, y: ROWS, smooth: 'cells', ramp: 'blues', range: [0, 0.4], label: 'p(word | topic)' })],
        {
          figure: fig,
          title,
          x: { label: title, show: false, limits: [-0.5, COLS.length - 0.5] },
          y: { label: 'row', limits: [-0.5, 2.5], ticks: { interval: 1 } },
          aspect: 'equal',
        },
      ),
    [z, title],
  )
}

/** Collapsed variational Bayes for LDA on a corpus drawn from the bars topics. */
export function LdaSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ docs: 100, seed: 1 })
  const corpus = useMemo(() => barsCorpus(v.docs, v.seed), [v.docs, v.seed])
  const job = useJob<LdaRun>({
    inputs: [corpus, v.seed],
    stages: [{ name: 'CVB0 sweeps', run: () => ldaRun(corpus, SWEEPS, v.seed) }],
  })
  // The last finished run stays on screen while a new corpus is fitted.
  const [run, setRun] = useState<LdaRun | null>(null)
  if (job.phase === 'done' && job.result !== undefined && job.result !== run) setRun(job.result)
  const count = run?.topics.length ?? 1
  const pb = usePlayback(count, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const step = Math.min(pb.frame, count - 1)
  const phi = useMemo(() => mosaic(run?.topics[step] ?? []), [run, step])
  const ll = run?.logLikelihood ?? []
  const buildTrue = useMosaic(TRUE_MOSAIC, 'true topics')
  const buildEstimate = useMosaic(phi, 'estimated topics at this sweep')
  const sweeps = useMemo(() => ll.map((_, i) => i), [ll])
  const buildLl = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'log p(w | θ̂, φ̂)', x: sweeps, y: ll, colour: slot(t, 0) }]),
          points([{ name: 'this sweep', x: [step], y: [ll[step] ?? Number.NaN], colour: t.fg, size: 9 }]),
        ],
        { figure: fig, x: { label: 'sweep', limits: [0, SWEEPS] }, y: { label: 'log p(w | θ̂, φ̂)' }, legend: false },
      ),
    [sweeps, ll, step, t],
  )
  const running = job.phase === 'running'
  const readouts: ReadoutItem[] = [
    { label: 'engine', value: 'collapsedMixtureAlgorithm (CVB0)' },
    { label: 'sweep', value: step },
    { label: 'log p(w | θ̂, φ̂)', value: formatNumber(ll[step] ?? Number.NaN) },
    ...(running ? [{ label: 'fitting', value: `${Math.round(job.progress * 100)}%` }] : []),
  ]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={pb}
      title="Collapsed variational Bayes for LDA on the bars corpus"
      purpose="With the document mixtures and the topics integrated out, LDA's posterior is over the word topics alone; collapsed variational Bayes updates each word's topic probabilities from everyone else's expected counts, and sweep by sweep the estimated topics turn into the bars."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <span className="text-muted-foreground text-xs font-medium">1 · corpus</span>
            <NumberField
              label="documents"
              value={v.docs}
              onChange={(docs) => set({ docs })}
              min={10}
              max={200}
              step={10}
              integer
            />
            <NumberField label="seed" value={v.seed} onChange={(seed) => set({ seed })} min={1} max={20} integer />
          </div>
          <div className="w-full">
            <Player controller={pb} stamp={(f) => `2 · sweep ${f}`} />
          </div>
        </div>
      }
      readouts={readouts}
      caption="Left: the six true topics (top) and the estimates at this sweep (bottom), each a 3 × 3 image of word probabilities; right: the log-likelihood of the words with the mixtures and topics at their expected counts, by sweep. Each document mixes the six bar topics with weights from Dir(0.3) and has 40 words. omai-engine's collapsedMixtureAlgorithm (CVB0) keeps a topic distribution per word and, each sweep, sets it to p(z = k | rest) ∝ (n_dk + α)(n_kw + β)/(n_k + Vβ) with the expected counts of every other word (the collapsed Gibbs conditional with counts in place of samples). The topics are unordered, so the learned ones match the true ones up to a permutation."
    >
      <div
        className="grid w-full grid-cols-1 gap-3 md:grid-cols-[3fr_2fr]"
        style={{ opacity: running && run !== null ? 0.6 : 1 }}
      >
        <div className="flex min-w-0 flex-col gap-1">
          <ResponsiveChart aspect={3.4} narrowAspect={2.4} build={buildTrue} />
          <ResponsiveChart aspect={3.4} narrowAspect={2.4} build={buildEstimate} />
        </div>
        <ResponsiveChart aspect={1.3} build={buildLl} />
      </div>
    </FigureFrame>
  )
}
