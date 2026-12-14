import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points, referenceLines, type Layer, columns, segments } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  usePlayback,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { beamSearchAlgorithm, decodingAlgorithm, type BeamState, type DecodeState } from 'omai-engine/nn'
import { keyFromPath } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { CHARS, characterModel, decode, encode, showChar } from '../_shared/character-language-model'

const TOP = 16
const V = CHARS.length
const PROMPT = 'mary had a '
const MAX_TOKENS = 35
const SEED = 0
const range = (n: number) => Array.from({ length: n }, (_, i) => i)

type Strategy = 'sampling' | 'greedy' | 'beam'
const STRATEGIES: { value: Strategy; label: string }[] = [
  { value: 'sampling', label: 'Sampling (temperature / top-p / top-k)' },
  { value: 'greedy', label: 'Greedy decoding (argmax)' },
  { value: 'beam', label: 'Beam search' },
]

type Decoded = { kind: 'tokens'; steps: DecodeState[] } | { kind: 'beam'; steps: BeamState[] }

export function DecodingStrategiesExplorer() {
  const t = useTokens()
  const { values: state, set } = useParams({
    strategy: 'sampling' as Strategy,
    temperature: 0.8,
    topP: 0.9,
    topK: 0,
    beams: 3,
  })
  const { strategy, temperature, topP, topK, beams } = state

  const lm = useMemo(() => characterModel(4), [])
  const promptIds = useMemo(() => encode(PROMPT), [])

  // The whole run up front, one state per generated token (the prompt first), for the player to scrub.
  const decoded = useMemo((): Decoded => {
    if (strategy === 'beam') {
      const search = beamSearchAlgorithm(lm, promptIds, {
        beamWidth: beams,
        maxNewTokens: MAX_TOKENS,
        lengthPenalty: 0,
        recordTree: true,
        eosId: null,
      })
      // The tree grows in place: keep a copy of it at each step.
      const steps = Array.from(iterate(search, { maxSteps: MAX_TOKENS }), (s) => ({
        ...s.state,
        tree: s.state.tree?.slice(),
      }))
      return { kind: 'beam', steps }
    }
    const alg = decodingAlgorithm(lm, promptIds, {
      maxNewTokens: MAX_TOKENS,
      eosId: null,
      ...(strategy === 'sampling'
        ? {
            sample: true,
            temperature,
            ...(topK > 0 ? { topK } : {}),
            ...(topP < 1 ? { topP } : {}),
            recordDistributions: true,
            key: keyFromPath(SEED, 'decode'),
          }
        : { recordDistributions: true }),
    })
    return { kind: 'tokens', steps: Array.from(iterate(alg, { maxSteps: MAX_TOKENS }), (s) => s.state) }
  }, [lm, promptIds, strategy, beams, temperature, topK, topP])

  const count = decoded.steps.length
  const playback = usePlayback(count, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [decoded, pause, seek])
  const pos = Math.max(0, Math.min(playback.frame, count - 1))

  const dist = useMemo(() => {
    if (decoded.kind !== 'tokens' || pos === 0) return null
    const st = decoded.steps[pos]
    const last = st.last
    if (!last?.probs || !last.processed || !last.kept) return null
    const probs = toFlat(last.probs) as number[]
    const processed = toFlat(last.processed) as number[]
    const kept = (toFlat(last.kept) as unknown[]).map(Boolean)
    const order = range(V)
      .sort((a, b) => probs[b] - probs[a])
      .slice(0, TOP)
    return {
      order,
      labels: order.map((k) => showChar(CHARS[k] ?? '')),
      raw: order.map((k) => probs[k]),
      filtered: order.map((k) => (kept[k] ? processed[k] : 0)),
      chosen: order.indexOf(last.token),
      keptMass: probs.reduce((a, p, k) => a + (kept[k] ? p : 0), 0),
      keptCount: kept.filter(Boolean).length,
      token: last.token,
      logprob: st.logprob,
    }
  }, [decoded, pos])

  const tree = useMemo(() => {
    if (decoded.kind !== 'beam') return null
    const st = decoded.steps[pos]
    const nodes = st.tree ?? []
    // Each step's candidates ranked by log-probability; the rank is the height (best at 0). Only the top 2 × width
    // candidates per step are drawn, so the pruned ones near the cut stay readable.
    const byStep = new Map<number, typeof nodes>()
    for (const n of nodes) byStep.set(n.step, [...(byStep.get(n.step) ?? []), n])
    const y = new Map<number, number>()
    for (const group of byStep.values())
      [...group]
        .sort((a, b) => b.logprob - a.logprob)
        .slice(0, 2 * beams)
        .forEach((n, r) => y.set(n.id, -r))
    const shown = nodes.filter((n) => y.has(n.id) && (n.parent < 0 || y.has(n.parent)))
    const best = new Set<number>()
    let node = st.best?.node ?? -1
    while (node >= 0) {
      best.add(node)
      node = nodes[node]?.parent ?? -1
    }
    const edges = (keep: boolean) =>
      shown
        .filter((n) => n.parent >= 0 && n.kept === keep)
        .map((n) => ({
          from: [n.step - 1, y.get(n.parent) ?? 0] as [number, number],
          to: [n.step, y.get(n.id) ?? 0] as [number, number],
        }))
    return {
      st,
      y,
      kept: shown.filter((n) => n.kept),
      pruned: shown.filter((n) => !n.kept),
      keptEdges: edges(true),
      prunedEdges: edges(false),
      bestPath: nodes.filter((n) => best.has(n.id)).sort((a, b) => a.step - b.step),
    }
  }, [decoded, pos, beams])

  const current = decoded.kind === 'tokens' ? decoded.steps[pos].tokens : (decoded.steps[pos].best?.tokens ?? promptIds)

  const buildDist = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (dist) {
        const xs = range(dist.order.length)
        layers.push(
          columns([
            { x: xs, height: dist.raw, width: 0.8, name: 'raw model probability', colour: t.muted, opacity: 1 },
          ]),
          columns([
            { x: xs, height: dist.filtered, width: 0.4, name: 'sampled distribution', colour: t.tab0, opacity: 1 },
          ]),
        )
        if (dist.chosen >= 0)
          layers.push(
            referenceLines({ x: [{ value: dist.chosen, label: 'sampled' }] }, { colour: t.fg, dash: 'dashed' }),
          )
      }
      const labels = dist?.labels ?? []
      return cartesian(layers, {
        figure: fig,
        x: {
          label: 'candidate token (ranked by model probability)',
          limits: [-0.5, TOP - 0.5],
          ticks: { interval: 1 },
          format: (v: number) => (Number.isInteger(v) ? (labels[v] ?? '') : ''),
        },
        y: { label: 'probability', limits: [0, 1] },
      })
    },
    [dist, t],
  )

  const buildTree = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (tree) {
        const yOf = (id: number) => tree.y.get(id) ?? 0
        layers.push(
          segments(tree.prunedEdges, { name: 'pruned', colour: t.muted, width: 1 }),
          segments(tree.keptEdges, { name: 'kept', colour: t.tab0, width: 1.5 }),
          lines([
            {
              name: 'best hypothesis',
              x: tree.bestPath.map((n) => n.step),
              y: tree.bestPath.map((n) => yOf(n.id)),
              colour: t.fg,
              width: 2.5,
            },
          ]),
          points([
            {
              name: 'pruned',
              x: tree.pruned.map((n) => n.step),
              y: tree.pruned.map((n) => yOf(n.id)),
              colour: t.muted,
              size: 4,
            },
            {
              name: 'kept',
              x: tree.kept.map((n) => n.step),
              y: tree.kept.map((n) => yOf(n.id)),
              colour: t.tab0,
              size: 6,
              labels: tree.kept.map((n) => (n.step > 0 ? showChar(CHARS[n.token] ?? '') : '')),
              labelPosition: 'top',
            },
          ]),
        )
      }
      return cartesian(layers, {
        figure: fig,
        x: { label: 'step', limits: [-0.5, MAX_TOKENS + 0.5] },
        y: { label: 'hypothesis rank', limits: [-(2 * beams - 1) - 0.5, 0.5], ticks: { interval: 1 } },
      })
    },
    [tree, beams, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Decoding strategies compared step by step"
      playback={playback}
      caption="Generation from the prompt 'mary had a ' by a character 4-gram Kneser–Ney model of the nursery rhymes. Step through the generated tokens with the player. Under sampling and greedy decoding the chart shows the next-token distribution: grey bars are the raw model probabilities, blue bars the distribution left after temperature, top-$p$ and top-$k$, and the dashed line the token chosen. Under beam search the chart shows the hypotheses by rank at each step: kept paths in blue, pruned candidates in grey and the best hypothesis in ink."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <Select label="Strategy" value={strategy} options={STRATEGIES} onChange={(v) => set({ strategy: v })} />
            {strategy === 'sampling' && (
              <>
                <NumberField
                  label="Temperature $T$"
                  value={temperature}
                  onChange={(v) => set({ temperature: v })}
                  min={0.2}
                  max={1.8}
                  step={0.1}
                  ladder={[0.5, 0.8, 1.0, 1.2]}
                />
                <NumberField
                  label="Nucleus top-$p$"
                  value={topP}
                  onChange={(v) => set({ topP: v })}
                  min={0.1}
                  max={1.0}
                  step={0.05}
                  ladder={[0.5, 0.8, 0.9, 1.0]}
                />
                <NumberField
                  label="Top-$k$ (0 = off)"
                  value={topK}
                  onChange={(v) => set({ topK: v })}
                  min={0}
                  max={20}
                  step={2}
                  integer
                  ladder={[0, 4, 10]}
                />
              </>
            )}
            {strategy === 'beam' && (
              <NumberField
                label="Beam width"
                value={beams}
                onChange={(v) => set({ beams: v })}
                min={2}
                max={6}
                step={1}
                integer
                ladder={[2, 3, 5]}
              />
            )}
          </div>
          <Player controller={playback} stamp={(k) => `token ${k} of ${count - 1}`} />
        </div>
      }
      readouts={
        dist
          ? [
              { label: 'Chosen token', value: `“${showChar(CHARS[dist.token] ?? '')}”` },
              { label: 'Tokens kept', value: `${dist.keptCount} of ${V}` },
              { label: 'Raw mass kept', value: formatNumber(dist.keptMass) },
              { label: 'Sequence log-probability', value: formatNumber(dist.logprob) },
            ]
          : tree
            ? [
                { label: 'Active beams', value: String(tree.st.live.length) },
                { label: 'Finished beams', value: String(tree.st.done.length) },
                { label: 'Best log-probability', value: formatNumber(tree.st.best?.logprob ?? 0) },
                { label: 'Best score', value: formatNumber(tree.st.best?.score ?? 0) },
              ]
            : [{ label: 'State', value: 'prompt prefix' }]
      }
    >
      <div className="mb-3 rounded border border-border bg-muted/30 px-3 py-2 font-mono text-sm leading-relaxed break-words whitespace-pre-wrap">
        <span className="font-semibold text-muted-foreground">Generated: </span>
        <span className="text-muted-foreground">{decode(promptIds)}</span>
        <span>{decode(current.slice(promptIds.length))}</span>
      </div>
      {tree ? (
        <ResponsiveChart aspect={720 / 300} narrowAspect={1.2} build={buildTree} />
      ) : dist ? (
        <ResponsiveChart aspect={720 / 300} narrowAspect={1.2} build={buildDist} />
      ) : (
        <div className="py-8 text-center text-sm text-muted-foreground">
          Step the player forward to view token distributions.
        </div>
      )}
    </FigureFrame>
  )
}
