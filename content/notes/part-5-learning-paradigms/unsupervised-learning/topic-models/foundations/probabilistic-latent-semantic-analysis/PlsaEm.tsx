import { useCallback, useEffect, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, useParams, usePlayback, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import {
  TRUE_TOPICS,
  V,
  VOCAB,
  alignTopics,
  klNmfTrace,
  logLikelihoodPerWord,
  plsaInit,
  plsaTrace,
  syntheticCorpus,
} from '../_shared/plsa'

/** Documents, training words per document and held-out words per document. */
const DOCS = 40
const LENGTH = 40
const HELD_OUT = 20

/** A topic–word table as cells: words across, topics up (topic 1 at the top). */
const table = (topics: number[][]) =>
  heatmap([...topics].reverse(), {
    x: VOCAB.map((_, w) => w),
    y: topics.map((_, z) => z),
    smooth: 'cells',
    ramp: palette.sequential,
    range: [0, 0.4],
    label: '$P(w \\mid z)$',
  })
const TRUE_TABLE = table(TRUE_TOPICS)

const wordAxis = {
  label: 'word',
  limits: [-0.5, V - 0.5] as [number, number],
  ticks: { interval: 1, rotate: 45 },
  format: (v: number) => (Number.isInteger(v) ? (VOCAB[v] ?? '') : ''),
}
const topicAxis = (n: number, label: string) => ({
  label,
  limits: [-0.5, n - 0.5] as [number, number],
  ticks: { interval: 1 },
  format: (v: number) => (Number.isInteger(v) ? String(n - v) : ''),
})

export function PlsaEm() {
  const { values, set } = useParams({ k: 3, tau: 1, iterations: 150, seed: 1 })
  const { k, tau, iterations, seed } = values
  const t = useTokens()
  const corpus = useMemo(() => syntheticCorpus(seed, DOCS, LENGTH, HELD_OUT), [seed])
  const truth = useMemo(
    () => logLikelihoodPerWord(corpus.heldOut, { topics: TRUE_TOPICS, mixtures: corpus.mixtures }),
    [corpus],
  )
  const run = useMemo(() => {
    const init = plsaInit(seed, DOCS, k)
    const em = plsaTrace(corpus.train, init, iterations, tau)
    const nmf = klNmfTrace(corpus.train, init, iterations)
    const train = em.map((f) => logLikelihoodPerWord(corpus.train, f))
    const held = em.map((f) => logLikelihoodPerWord(corpus.heldOut, f))
    const best = held.indexOf(Math.max(...held))
    return {
      topics: em.map((f) => alignTopics(f.topics)),
      train,
      held,
      nmf: nmf.map((f) => logLikelihoodPerWord(corpus.train, f)),
      best,
      range: fitRange([...train, ...held, truth]),
    }
  }, [corpus, truth, seed, k, tau, iterations])

  const walk = usePlayback(iterations + 1, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const step = Math.min(walk.frame, iterations)
  const learned = useMemo(() => table(run.topics[step]), [run, step])

  const buildTrue = useCallback(
    (fig: Figure) => cartesian([TRUE_TABLE], { figure: fig, x: wordAxis, y: topicAxis(3, 'true topic') }),
    [],
  )
  const buildLearned = useCallback(
    (fig: Figure) => cartesian([learned], { figure: fig, x: wordAxis, y: topicAxis(k, 'learned topic') }),
    [learned, k],
  )
  const buildCurves = useCallback(
    (fig: Figure) => {
      const xs = Array.from({ length: step + 1 }, (_, i) => i)
      return cartesian(
        [
          lines([
            {
              name: 'truth, held out',
              x: [0, iterations],
              y: [truth, truth],
              colour: t.muted,
              width: 1.5,
              dash: 'dotted',
            },
            {
              name: 'KL-NMF (engine), training',
              x: xs,
              y: run.nmf.slice(0, step + 1),
              colour: t.tab2,
              width: 1.5,
              dash: 'dashed',
            },
            { name: 'pLSA EM, training', x: xs, y: run.train.slice(0, step + 1), colour: t.tab0, width: 2 },
            { name: 'pLSA EM, held out', x: xs, y: run.held.slice(0, step + 1), colour: t.tab1, width: 2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'EM iteration', limits: [0, iterations] },
          y: { label: 'log-likelihood per word', limits: run.range },
        },
      )
    },
    [run, step, iterations, truth, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="EM for pLSA: topics, training fit and held-out fit"
      playback={walk}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-2">
            <NumberField label="topics $K$" value={k} onChange={(v) => set({ k: v })} min={1} max={8} integer />
            <NumberField
              label="temperature $\tau$"
              value={tau}
              onChange={(v) => set({ tau: v })}
              min={0.5}
              max={1}
              step={0.05}
              ladder={[0.7, 0.8, 0.9, 1]}
            />
            <NumberField
              label="EM iterations"
              value={iterations}
              onChange={(v) => set({ iterations: v })}
              min={10}
              max={1000}
              integer
              ladder={[50, 150, 400]}
            />
            <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} integer />
          </div>
          <Player controller={walk} stamp={(i) => `iteration ${i} of ${iterations}`} />
        </div>
      }
      readouts={[
        { label: 'iteration', value: String(step) },
        { label: 'training log-likelihood per word', value: formatNumber(run.train[step]) },
        { label: 'held-out log-likelihood per word', value: formatNumber(run.held[step]) },
        { label: 'best held-out at iteration', value: String(run.best) },
      ]}
      caption={`A corpus of ${DOCS} documents over twelve words was drawn from three true topics (top left), each putting 85% of its mass on a block of four words; each document mixes them with weights from a Dirichlet(0.5). EM fits pLSA to ${LENGTH} words per document and is scored on ${HELD_OUT} further words per document drawn from the same mixtures. Play through the iterations: the learned topics (top right, matched to the true ones for display) sharpen into the blocks, and both log-likelihoods rise (bottom; training blue, held out orange). The green dashed curve is the engine's KL-divergence NMF from the same start, read as a pLSA fit; it climbs a little faster and levels off at the same value. The grey dotted line is the held-out log-likelihood of the true model. Raise $K$ to 6: the training curve keeps rising while the held-out curve peaks within about 20 iterations and then falls, which is pLSA overfitting. Lower $\\tau$ to 0.8 (tempered EM) and the held-out curve stops falling.`}
    >
      {/* The topic matrices side by side, the curves full width below: in a third of the row the four-row legend left a
          50 px plot. */}
      <div className="flex flex-col gap-4">
        <div className="grid gap-4 md:grid-cols-2">
          <ResponsiveChart className="min-w-0" aspect={360 / 260} narrowAspect={240 / 200} build={buildTrue} />
          <ResponsiveChart className="min-w-0" aspect={360 / 260} narrowAspect={240 / 200} build={buildLearned} />
        </div>
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.1} build={buildCurves} />
      </div>
    </FigureFrame>
  )
}
