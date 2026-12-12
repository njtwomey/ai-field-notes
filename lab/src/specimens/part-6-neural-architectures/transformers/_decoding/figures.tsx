/**
 * Specimens of omai-engine's decoding: greedy decoding, sampling (temperature, top-k, top-p, repetition penalty) and
 * beam search over a Kneser-Ney character n-gram model or a tiny GPT trained in the page's worker, and speculative
 * decoding with a low-order n-gram drafting for a higher-order one. The models are composed in `models.ts`.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  beamSearchAlgorithm,
  decodingAlgorithm,
  perplexity,
  speculativeAlgorithm,
  type BeamNode,
  type BeamState,
  type DecodeState,
  type LanguageModel,
  type SpeculativeState,
} from 'omai-engine/nn'
import { keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { slot } from '@lab/kit/plot/data'
import { bars, cartesian, lines, points, referenceLines, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { TrainBar, useWorkerRun } from '../../_shared/worker-run'
import { ALPHABET, charOf, gptLanguageModel, IDS, ngramLanguageModel, show, TOKENIZER, V, type GptRun } from './models'

const fmt = (v: number | undefined) => (v !== undefined && Number.isFinite(v) ? formatNumber(v) : '—')
const TOP = 20
const createGptWorker = () => new Worker(new URL('./gpt.worker.ts', import.meta.url), { type: 'module' })

/** The generated text with the prompt muted and the token of the current step highlighted. */
function TextStrip({
  tokens,
  promptLength,
  current,
}: {
  tokens: readonly number[]
  promptLength: number
  current: number
}) {
  return (
    <div className="mb-2 rounded border border-border bg-muted/30 px-2 py-1.5 font-mono text-sm leading-relaxed break-words whitespace-pre-wrap">
      {tokens.map((k, i) => (
        <span
          key={i}
          className={
            i === current ? 'rounded-sm bg-foreground text-background' : i < promptLength ? 'text-muted-foreground' : ''
          }
        >
          {charOf(k)}
        </span>
      ))}
    </div>
  )
}

/** A playback that opens at step 1 (step 0 is the prompt alone) whenever `trace` changes. */
function useFromStepOne(count: number, trace: unknown) {
  const playback = usePlayback(Math.max(1, count), { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(count > 1 ? 1 : 0)
  }, [trace, count, pause, seek])
  return playback
}

// ---------------------------------------------------------------------------------------------------------------------
// 1. Decoding strategies over an n-gram model or a tiny GPT trained in the worker.

type ModelName = 'ngram' | 'gpt'
type Strategy = 'greedy' | 'sampling' | 'beam'
const MODELS: { value: ModelName; label: string }[] = [
  { value: 'ngram', label: 'Kneser–Ney n-gram' },
  { value: 'gpt', label: 'tiny GPT (trained here)' },
]
const STRATEGIES: { value: Strategy; label: string }[] = [
  { value: 'greedy', label: 'greedy' },
  { value: 'sampling', label: 'sampling' },
  { value: 'beam', label: 'beam search' },
]

type Decoded =
  | { kind: 'tokens'; steps: DecodeState[] }
  | { kind: 'beam'; steps: BeamState[]; treeLength: number[]; tree: readonly BeamNode[] }

export function DecodingSpecimen() {
  const t = useTokens()
  const [prompt, setPrompt] = useState('mary had a ')
  const { values: v, set } = useParams({
    model: 'ngram' as ModelName,
    order: 4,
    trainSteps: 300,
    gptSeed: 1,
    strategy: 'sampling' as Strategy,
    temperature: 1,
    topK: 0,
    topP: 0.9,
    penalty: 1,
    beams: 3,
    lengthPenalty: 0,
    tokens: 30,
    seed: 0,
  })
  const { model: which, order, strategy, temperature, topK, topP, penalty, beams, lengthPenalty, seed } = v
  const maxTokens = v.tokens

  // The GPT trains in the page's worker; decoding uses the last finished run.
  const training = useWorkerRun<{ steps: number; seed: number }, GptRun>(
    { steps: v.trainSteps, seed: v.gptSeed },
    (s) => s,
    createGptWorker,
    'GPT training',
  )
  const gpt = training.shown?.result ?? null
  const ngram = useMemo(() => ngramLanguageModel(order), [order])
  const gptLm = useMemo(() => (gpt ? gptLanguageModel(gpt) : null), [gpt])
  const lm: LanguageModel | null = which === 'ngram' ? ngram : gptLm
  const promptIds = useMemo(
    // Characters the corpus never uses are dropped.
    () => TOKENIZER.encode([...prompt.toLowerCase()].filter((c) => ALPHABET.includes(c)).join('')),
    [prompt],
  )

  const decoded = useMemo((): Decoded | null => {
    if (!lm || promptIds.length === 0) return null
    if (strategy === 'beam') {
      const steps: BeamState[] = []
      const treeLength: number[] = []
      for (const s of iterate(
        beamSearchAlgorithm(lm, promptIds, {
          beamWidth: beams,
          maxNewTokens: maxTokens,
          lengthPenalty,
          recordTree: true,
          eosId: null,
        }),
        { seed: 0, maxSteps: maxTokens },
      )) {
        steps.push(s.state)
        treeLength.push(s.state.tree?.length ?? 0)
      }
      return { kind: 'beam', steps, treeLength, tree: steps[steps.length - 1]?.tree ?? [] }
    }
    const steps: DecodeState[] = []
    for (const s of iterate(
      decodingAlgorithm(lm, promptIds, {
        maxNewTokens: maxTokens,
        sample: strategy === 'sampling',
        ...(strategy === 'sampling'
          ? {
              temperature,
              ...(topK > 0 ? { topK } : {}),
              ...(topP < 1 ? { topP } : {}),
              ...(penalty !== 1 ? { repetitionPenalty: penalty } : {}),
            }
          : {}),
        key: keyFromPath(seed, 'lab-decode'),
        recordDistributions: true,
        eosId: null,
      }),
      { seed: 0, maxSteps: maxTokens },
    ))
      steps.push(s.state)
    return { kind: 'tokens', steps }
  }, [lm, promptIds, maxTokens, strategy, beams, lengthPenalty, temperature, topK, topP, penalty, seed])

  const count = decoded?.steps.length ?? 1
  const playback = useFromStepOne(count, decoded)
  const pos = Math.max(0, Math.min(playback.frame, count - 1))

  // The distribution panel (token decoders): the step's raw and processed distributions over the top tokens.
  const dist = useMemo(() => {
    if (!decoded || decoded.kind !== 'tokens' || pos === 0) return null
    const last = decoded.steps[pos]?.last
    if (!last?.probs || !last.processed || !last.kept) return null
    const probs = toFlat(last.probs)
    const processed = toFlat(last.processed)
    const kept = toFlat(last.kept)
    const order = Array.from({ length: V }, (_, i) => i)
      .sort((a, b) => (probs[b] ?? 0) - (probs[a] ?? 0))
      .slice(0, TOP)
    return {
      labels: order.map((k) => `${show(charOf(k))}${k === last.token ? ' ✓' : ''}`),
      raw: order.map((k) => probs[k] ?? 0),
      filtered: order.map((k) => (kept[k] ? (processed[k] ?? 0) : 0)),
      keptMass: probs.reduce((a, p, k) => a + (kept[k] ? p : 0), 0),
      keptCount: kept.filter(Boolean).length,
      token: last.token,
      logprob: decoded.steps[pos]?.logprob ?? Number.NaN,
    }
  }, [decoded, pos])

  // The beam tree up to the current step: x = step, y = minus the rank of the node among its step's candidates.
  const tree = useMemo(() => {
    if (!decoded || decoded.kind !== 'beam') return null
    const st = decoded.steps[pos]
    if (!st) return null
    const nodes = decoded.tree.slice(0, decoded.treeLength[pos] ?? 0)
    const byStep = new Map<number, BeamNode[]>()
    for (const n of nodes) byStep.set(n.step, [...(byStep.get(n.step) ?? []), n])
    const y = new Map<number, number>()
    for (const group of byStep.values())
      [...group].sort((a, b) => b.logprob - a.logprob).forEach((n, r) => y.set(n.id, -r))
    const yOf = (id: number) => y.get(id) ?? 0
    const byId = new Map(nodes.map((n) => [n.id, n]))
    const best: BeamNode[] = []
    let id = st.best?.node ?? -1
    while (id >= 0) {
      const n = byId.get(id)
      if (!n) break
      best.unshift(n)
      id = n.parent
    }
    const edges = (keep: boolean) => {
      const x: number[] = []
      const ys: number[] = []
      for (const n of nodes) {
        if (n.parent < 0 || n.kept !== keep) continue
        x.push(n.step - 1, n.step, Number.NaN)
        ys.push(yOf(n.parent), yOf(n.id), Number.NaN)
      }
      return { x, y: ys }
    }
    const kept = nodes.filter((n) => n.kept)
    const pruned = nodes.filter((n) => !n.kept)
    return { st, yOf, kept, pruned, best, keptEdges: edges(true), prunedEdges: edges(false) }
  }, [decoded, pos])

  const current =
    decoded?.kind === 'tokens'
      ? (decoded.steps[pos]?.tokens ?? promptIds)
      : decoded?.kind === 'beam'
        ? (decoded.steps[pos]?.best?.tokens ?? promptIds)
        : promptIds

  const buildDist = useCallback(
    (fig: Figure) =>
      cartesian(
        dist
          ? [
              bars(dist.labels, [
                { name: 'model probability', values: dist.raw, colour: t.muted },
                { name: 'sampled from', values: dist.filtered, colour: slot(t, 0) },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'next token (most probable first; ✓ chosen)' },
          y: { label: 'probability', limits: [0, 1] },
        },
      ),
    [dist, t],
  )
  const buildTree = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (tree) {
        layers.push(
          lines([
            { name: 'pruned', x: tree.prunedEdges.x, y: tree.prunedEdges.y, colour: t.muted, width: 1 },
            { name: 'kept', x: tree.keptEdges.x, y: tree.keptEdges.y, colour: slot(t, 0), width: 1.5 },
            {
              name: 'best',
              x: tree.best.map((n) => n.step),
              y: tree.best.map((n) => tree.yOf(n.id)),
              colour: t.fg,
              width: 2.5,
            },
          ]),
        )
        if (tree.pruned.length > 0)
          layers.push(
            points([
              {
                name: 'pruned',
                x: tree.pruned.map((n) => n.step),
                y: tree.pruned.map((n) => tree.yOf(n.id)),
                colour: t.muted,
                size: 4,
                outline: false,
              },
            ]),
          )
        const labelled = tree.kept.filter((n) => n.step > 0)
        if (labelled.length > 0)
          layers.push(
            points([
              {
                name: 'kept',
                x: labelled.map((n) => n.step),
                y: labelled.map((n) => tree.yOf(n.id)),
                colour: slot(t, 0),
                size: 6,
                labels: labelled.map((n) => show(charOf(n.token))),
                labelPosition: 'top',
              },
            ]),
          )
      }
      return cartesian(layers, {
        figure: fig,
        x: { label: 'step', limits: [-0.5, maxTokens + 0.5] },
        y: { label: 'rank by log-probability (0 best)' },
      })
    },
    [tree, maxTokens, t],
  )
  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian(
        gpt
          ? [lines([{ name: 'loss', x: gpt.losses.map((_, i) => i + 1), y: gpt.losses, colour: slot(t, 1), width: 2 }])]
          : [],
        {
          figure: fig,
          legend: false,
          x: { label: 'training step' },
          y: { label: 'loss (nats per character)' },
        },
      ),
    [gpt, t],
  )
  const ngramPerplexity = useMemo(() => perplexity(ngram, IDS.slice(0, 300)), [ngram])
  const readouts = dist
    ? [
        { label: 'chosen', value: `“${show(charOf(dist.token))}”` },
        { label: 'tokens kept', value: `${dist.keptCount} of ${V}` },
        { label: 'raw mass kept', value: fmt(dist.keptMass) },
        { label: 'log p of the text', value: fmt(dist.logprob) },
      ]
    : tree
      ? [
          { label: 'live beams', value: String(tree.st.live.length) },
          { label: 'finished', value: String(tree.st.done.length) },
          { label: 'best log p', value: fmt(tree.st.best?.logprob) },
          { label: 'best score', value: fmt(tree.st.best?.score) },
        ]
      : [{ label: 'step', value: 'the prompt' }]
  const modelReadouts = [
    {
      label: 'model',
      value:
        which === 'ngram'
          ? `Kneser–Ney, order ${order}`
          : gpt
            ? `GPT, ${gpt.steps} training steps`
            : 'GPT not trained yet',
    },
    ...(which === 'ngram' ? [{ label: 'perplexity on the corpus', value: fmt(ngramPerplexity) }] : []),
    ...(which === 'gpt' && gpt ? [{ label: 'training loss', value: fmt(gpt.losses[gpt.losses.length - 1]) }] : []),
  ]
  const gptStatus = training.running
    ? `${Math.round(training.progress * v.trainSteps)} / ${v.trainSteps} steps`
    : gpt
      ? `trained for ${gpt.steps} steps`
      : ''
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Decoding strategies"
      purpose="A language model gives a distribution over the next token; greedy decoding takes its mode, sampling draws from it after temperature, top-k, top-p and a repetition penalty reshape it, and beam search keeps the few most probable continuations at once."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <label className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
            prompt
            <input
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              className="h-8 max-w-xs flex-1 rounded-md border border-input bg-background px-2 font-mono text-sm text-foreground"
              aria-label="prompt"
            />
          </label>
          <ControlPanel title="1 · model" columns={3}>
            <Select label="model" value={which} options={MODELS} onChange={(m) => set({ model: m })} />
            {which === 'ngram' ? (
              <NumberField
                label="n-gram order"
                value={order}
                onChange={(o) => set({ order: o })}
                min={1}
                max={7}
                step={1}
                integer
              />
            ) : (
              <>
                <NumberField
                  label="training steps"
                  value={v.trainSteps}
                  onChange={(s) => set({ trainSteps: s })}
                  min={10}
                  max={3000}
                  step={10}
                  integer
                  ladder={[100, 300, 600]}
                />
                <NumberField
                  label="initialisation seed"
                  value={v.gptSeed}
                  onChange={(s) => set({ gptSeed: s })}
                  min={0}
                  max={9999}
                  step={1}
                  integer
                />
              </>
            )}
          </ControlPanel>
          {which === 'gpt' && <TrainBar run={training} status={gptStatus} label="Train the GPT" />}
          <ControlPanel title="2 · strategy" columns={3}>
            <Select label="strategy" value={strategy} options={STRATEGIES} onChange={(s) => set({ strategy: s })} />
            {strategy === 'sampling' && (
              <>
                <NumberField
                  label="temperature"
                  value={temperature}
                  onChange={(x) => set({ temperature: x })}
                  min={0.1}
                  max={2}
                  step={0.05}
                />
                <NumberField
                  label="top-k (0: off)"
                  value={topK}
                  onChange={(x) => set({ topK: x })}
                  min={0}
                  max={20}
                  step={1}
                  integer
                />
                <NumberField
                  label="top-p"
                  value={topP}
                  onChange={(x) => set({ topP: x })}
                  min={0.05}
                  max={1}
                  step={0.01}
                />
                <NumberField
                  label="repetition penalty"
                  value={penalty}
                  onChange={(x) => set({ penalty: x })}
                  min={1}
                  max={2}
                  step={0.05}
                />
              </>
            )}
            {strategy === 'beam' && (
              <>
                <NumberField
                  label="beams"
                  value={beams}
                  onChange={(x) => set({ beams: x })}
                  min={1}
                  max={8}
                  step={1}
                  integer
                />
                <NumberField
                  label="length penalty α"
                  value={lengthPenalty}
                  onChange={(x) => set({ lengthPenalty: x })}
                  min={0}
                  max={2}
                  step={0.1}
                />
              </>
            )}
          </ControlPanel>
          <ControlPanel title="3 · run" columns={2}>
            <NumberField
              label="tokens to generate"
              value={maxTokens}
              onChange={(x) => set({ tokens: x })}
              min={5}
              max={60}
              step={1}
              integer
            />
            {strategy === 'sampling' && (
              <NumberField
                label="seed"
                value={seed}
                onChange={(x) => set({ seed: x })}
                min={0}
                max={50}
                step={1}
                integer
              />
            )}
          </ControlPanel>
          {decoded && <Player controller={playback} stamp={(k) => `4 · token ${k} of ${count - 1}`} />}
        </div>
      }
      readouts={[...readouts, ...modelReadouts]}
      caption="omai-engine decodingAlgorithm (greedy or sampling, with recordDistributions) and beamSearchAlgorithm (with recordTree) over a Kneser–Ney character n-gram model (ngramModel) or a tiny GPT (blocks.TransformerLM, width 32, two blocks of two heads) trained on nursery rhymes in the page's worker (press Train; decoding uses the trained parameters). The player opens at token 1: step 0 is the prompt alone. The strip shows the text with the prompt muted and the current token highlighted. Token decoders: grey bars are the model's probabilities, coloured bars the processed distribution actually sampled; grey alone means cut off by top-k or top-p. Beam search: every candidate by step and rank, kept ones coloured with their character, the best hypothesis in ink."
    >
      <TextStrip tokens={current} promptLength={promptIds.length} current={pos > 0 ? current.length - 1 : -1} />
      {which === 'gpt' && !gpt ? (
        <div className="py-8 text-center text-sm text-muted-foreground">Train the GPT to decode from it.</div>
      ) : tree ? (
        <ResponsiveChart aspect={720 / 320} narrowAspect={1.2} build={buildTree} />
      ) : dist ? (
        <div className={`grid grid-cols-1 gap-2 ${which === 'gpt' ? 'md:grid-cols-[2fr_1fr]' : ''}`}>
          <ResponsiveChart aspect={which === 'gpt' ? 1.8 : 720 / 280} narrowAspect={1.2} build={buildDist} />
          {which === 'gpt' && gpt && <ResponsiveChart aspect={1.1} build={buildLoss} />}
        </div>
      ) : (
        <div className="py-8 text-center text-sm text-muted-foreground">
          Step the player to see each token’s distribution.
        </div>
      )}
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. Speculative decoding: a cheap n-gram drafts, a larger one verifies.

/** The expected tokens per target call at acceptance rate α and lookahead γ: (1 − α^(γ+1)) / (1 − α). */
const expectedTokensPerCall = (alpha: number, gamma: number) =>
  alpha >= 1 ? gamma + 1 : (1 - alpha ** (gamma + 1)) / (1 - alpha)

export function SpeculativeSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({
    target: 6,
    draft: 2,
    lookahead: 4,
    temperature: 1,
    seed: 0,
    greedyline: true as boolean,
  })
  const { target, draft, lookahead, temperature, seed, greedyline } = v
  const models = useMemo(
    () => ({ target: ngramLanguageModel(target), draft: ngramLanguageModel(draft) }),
    [target, draft],
  )
  const prompt = useMemo(() => TOKENIZER.encode('the '), [])
  const steps = useMemo(() => {
    const out: SpeculativeState[] = []
    for (const s of iterate(
      speculativeAlgorithm(models.target, models.draft, prompt, {
        gamma: lookahead,
        maxNewTokens: 80,
        temperature,
        key: keyFromPath(seed, 'lab-spec'),
        eosId: null,
      }),
      { seed: 0, maxSteps: 80 },
    ))
      out.push(s.state)
    return out
  }, [models, prompt, lookahead, temperature, seed])
  const playback = useFromStepOne(steps.length, steps)
  const pos = Math.max(0, Math.min(playback.frame, steps.length - 1))
  const at = steps[pos]
  const round = at?.round
  const alpha = at && at.proposed > 0 ? at.accepted / at.proposed : Number.NaN
  const calls = useMemo(() => steps.map((s) => s.targetCalls), [steps])
  const generated = useMemo(() => steps.map((s) => s.generated.length), [steps])
  const buildRound = useCallback(
    (fig: Figure) => {
      const labels = round ? round.drafted.map((k, i) => `${i + 1}: ${show(charOf(k))}`) : []
      const acc = round ? round.drafted.map((_, i) => round.acceptance[i] ?? 0) : []
      return cartesian(
        round
          ? [
              bars(
                labels,
                [
                  { name: 'accepted', values: acc.map((a, i) => (i < round.accepted ? a : 0)), colour: slot(t, 0) },
                  {
                    name: 'rejected or not reached',
                    values: acc.map((a, i) => (i >= round.accepted ? a : 0)),
                    colour: t.muted,
                  },
                ],
                { stacked: true },
              ),
            ]
          : [],
        { figure: fig, x: { label: 'draft token' }, y: { label: 'acceptance min(1, p/q)', limits: [0, 1] } },
      )
    },
    [round, t],
  )
  const buildCalls = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'speculative', x: calls, y: generated, colour: slot(t, 0), width: 2, markers: true },
            ...(greedyline
              ? [{ name: 'one per call', x: calls, y: calls, colour: t.muted, width: 1.5, dash: 'dashed' as const }]
              : []),
          ]),
          ...(at ? [referenceLines({ x: [{ value: at.targetCalls, label: 'now' }] }, { dash: 'dashed' })] : []),
        ],
        { figure: fig, x: { label: 'target calls' }, y: { label: 'tokens generated' } },
      ),
    [calls, generated, greedyline, at, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Speculative decoding"
      purpose="A small model drafts γ tokens and the large one verifies them in one pass, keeping each with probability min(1, p/q) and resampling the first rejection from the residual, so the text is distributed exactly as the large model's while each of its calls yields several tokens."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · models" columns={2}>
            <NumberField
              label="target n-gram order"
              value={target}
              onChange={(x) => set({ target: x })}
              min={3}
              max={7}
              step={1}
              integer
            />
            <NumberField
              label="draft n-gram order"
              value={draft}
              onChange={(x) => set({ draft: x })}
              min={1}
              max={4}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · speculation" columns={4}>
            <NumberField
              label="lookahead γ"
              value={lookahead}
              onChange={(x) => set({ lookahead: x })}
              min={1}
              max={8}
              step={1}
              integer
            />
            <NumberField
              label="temperature"
              value={temperature}
              onChange={(x) => set({ temperature: x })}
              min={0.3}
              max={1.5}
              step={0.05}
            />
            <NumberField
              label="seed"
              value={seed}
              onChange={(x) => set({ seed: x })}
              min={0}
              max={50}
              step={1}
              integer
            />
            <Toggle
              label="one token per call (no speculation)"
              value={greedyline}
              onChange={(x) => set({ greedyline: x })}
            />
          </ControlPanel>
          <Player controller={playback} stamp={(k) => `3 · round ${k} of ${steps.length - 1}`} />
        </div>
      }
      readouts={[
        ...(round
          ? [
              { label: 'drafted', value: String(round.drafted.length) },
              { label: 'accepted', value: String(round.accepted) },
              {
                label: 'then',
                value:
                  round.correction === undefined
                    ? '—'
                    : `${round.bonus ? 'bonus' : 'resampled'} “${show(charOf(round.correction))}”`,
              },
            ]
          : [{ label: 'round', value: 'none yet' }]),
        { label: 'acceptance rate α̂', value: fmt(alpha) },
        {
          label: 'tokens per target call',
          value: fmt((at?.generated.length ?? 0) / Math.max(1, at?.targetCalls ?? 0)),
        },
        {
          label: 'expected per call at α̂',
          value: Number.isFinite(alpha) ? fmt(expectedTokensPerCall(alpha, lookahead)) : '—',
        },
      ]}
      caption="omai-engine speculativeAlgorithm with Kneser–Ney character n-gram models of two orders (ngramModel) as target and draft, from the prompt “the ”. Left: each draft token of the round with its acceptance probability, accepted ones coloured, the first rejection and the rest grey. Right: tokens generated against target calls; the dashed line is one token per call. The expected tokens per call at acceptance rate α is (1 − α^(γ+1)) / (1 − α)."
    >
      <TextStrip tokens={at?.tokens ?? prompt} promptLength={prompt.length} current={-1} />
      <div className="mb-2 text-xs text-muted-foreground">
        {TOKENIZER.decode(at?.tokens ?? prompt).length} characters
      </div>
      <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
        <ResponsiveChart aspect={1.4} build={buildRound} />
        <ResponsiveChart aspect={1.4} build={buildCalls} />
      </div>
    </FigureFrame>
  )
}
