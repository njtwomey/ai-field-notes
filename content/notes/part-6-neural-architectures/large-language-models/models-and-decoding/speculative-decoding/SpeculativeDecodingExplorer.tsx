import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points, referenceLines, type Layer, columns } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, usePlayback, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { speculativeAlgorithm, type SpeculativeState } from 'omai-engine/nn'
import { keyFromPath } from 'omai-engine/random'
import { iterate } from 'omai-engine/trace'
import { CHARS, characterModel, decode, encode, showChar } from '../_shared/character-language-model'
import { expectedTokensPerCall } from '../_shared/speculative-throughput'

const PROMPT = 'the '
const MAX_TOKENS = 80
const SEED = 0
const range = (n: number) => Array.from({ length: n }, (_, i) => i)

export function SpeculativeDecodingExplorer() {
  const t = useTokens()
  const { values: state, set } = useParams({ targetOrder: 6, draftOrder: 2, lookahead: 4, temperature: 1.0 })
  const { targetOrder, draftOrder, lookahead, temperature } = state

  const prompt = useMemo(() => encode(PROMPT), [])

  // Every round up front (the prompt first), for the player to scrub.
  const steps = useMemo((): SpeculativeState[] => {
    const alg = speculativeAlgorithm(characterModel(targetOrder), characterModel(draftOrder), prompt, {
      gamma: lookahead,
      maxNewTokens: MAX_TOKENS,
      temperature,
      eosId: null,
      key: keyFromPath(SEED, 'speculative'),
    })
    return Array.from(iterate(alg, { maxSteps: MAX_TOKENS }), (s) => s.state)
  }, [targetOrder, draftOrder, lookahead, temperature, prompt])

  const playback = usePlayback(steps.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [steps, pause, seek])
  const pos = Math.max(0, Math.min(playback.frame, steps.length - 1))
  const at = steps[pos]
  const round = at.round
  const alpha = at.proposed > 0 ? at.accepted / at.proposed : Number.NaN

  const calls = useMemo(() => steps.map((s) => s.targetCalls), [steps])
  const generated = useMemo(() => steps.map((s) => s.generated.length), [steps])

  const buildAcceptance = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (round) {
        const xs = range(round.acceptance.length)
        const accepted = xs.filter((i) => i < round.accepted)
        const rejected = xs.filter((i) => i >= round.accepted)
        if (accepted.length)
          layers.push(
            columns([
              {
                x: accepted,
                height: accepted.map((i) => round.acceptance[i]),
                width: 0.7,
                name: 'accepted',
                colour: t.tab0,
                opacity: 1,
              },
            ]),
          )
        if (rejected.length)
          layers.push(
            columns([
              {
                x: rejected,
                height: rejected.map((i) => round.acceptance[i]),
                width: 0.7,
                name: 'rejected',
                colour: t.muted,
                opacity: 1,
              },
            ]),
          )
      }
      const labels = round ? round.drafted.map((k, i) => `${i + 1}: ${showChar(CHARS[k] ?? '')}`) : []
      return cartesian(layers, {
        figure: fig,
        x: {
          label: 'draft token',
          limits: [-0.5, Math.max(lookahead, 1) - 0.5],
          ticks: { interval: 1 },
          format: (v: number) => (Number.isInteger(v) ? (labels[v] ?? '') : ''),
        },
        y: { label: 'acceptance min(1, p/q)', limits: [0, 1] },
      })
    },
    [round, lookahead, t],
  )

  const buildCalls = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'standard autoregressive (1:1)', x: calls, y: calls, colour: t.muted, width: 1.5, dash: 'dashed' },
            { name: 'speculative decoding', x: calls, y: generated, colour: t.tab0, width: 2 },
          ]),
          points([{ x: calls, y: generated, colour: t.tab0, size: 4 }]),
          // The label on the right of the line, inside the plot, so at call 0 it stays clear of the y axis ticks.
          referenceLines(
            { x: [{ value: at.targetCalls, label: 'current step' }] },
            { colour: t.fg, dash: 'dashed', labelPosition: 'insideEndBottom' },
          ),
        ],
        {
          figure: fig,
          x: { label: 'target model calls', limits: { kind: 'auto', includeZero: true } },
          y: { label: 'tokens generated', limits: { kind: 'auto', includeZero: true } },
        },
      ),
    [calls, generated, at.targetCalls, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Speculative decoding in action"
      playback={playback}
      caption="Speculative decoding of nursery-rhyme text from the prompt 'the ', with a small character n-gram model (order 2 by default) drafting for a larger one (order 6). Left: the acceptance probability $\min(1, p/q)$ of each draft token in the current round; coloured bars were accepted, grey bars rejected or never checked. Right: tokens generated against target-model calls; plain decoding follows the dashed line, one token per call, and every point above it is a call saved. The predicted tokens per call assume that each draft is accepted independently at the measured rate $\hat{\alpha}$."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="Target n-gram order"
              value={targetOrder}
              onChange={(v) => set({ targetOrder: v })}
              min={3}
              max={7}
              step={1}
              integer
              ladder={[4, 5, 6]}
            />
            <NumberField
              label="Draft n-gram order"
              value={draftOrder}
              onChange={(v) => set({ draftOrder: v })}
              min={1}
              max={4}
              step={1}
              integer
              ladder={[1, 2, 3]}
            />
            <NumberField
              label="Lookahead window $\gamma$"
              value={lookahead}
              onChange={(v) => set({ lookahead: v })}
              min={1}
              max={8}
              step={1}
              integer
              ladder={[2, 4, 6]}
            />
            <NumberField
              label="Sampling temperature"
              value={temperature}
              onChange={(v) => set({ temperature: v })}
              min={0.3}
              max={1.5}
              step={0.1}
              ladder={[0.7, 1.0, 1.2]}
            />
          </div>
          <Player controller={playback} stamp={(k) => `round ${k} of ${steps.length - 1}`} />
        </div>
      }
      readouts={[
        ...(round
          ? [
              { label: 'Drafted tokens', value: String(round.drafted.length) },
              { label: 'Accepted tokens', value: String(round.accepted) },
              {
                label: 'Correction/bonus',
                value:
                  round.correction === undefined
                    ? '—'
                    : `${round.bonus ? 'bonus' : 'resampled'} “${showChar(CHARS[round.correction] ?? '')}”`,
              },
            ]
          : [{ label: 'Round', value: 'prompt' }]),
        { label: 'Acceptance rate $\\hat{\\alpha}$', value: Number.isFinite(alpha) ? formatNumber(alpha) : '—' },
        { label: 'Tokens per target call', value: formatNumber(at.generated.length / Math.max(1, at.targetCalls)) },
        {
          label: 'Predicted tokens per call',
          value: Number.isFinite(alpha) ? formatNumber(expectedTokensPerCall(alpha, lookahead)) : '—',
        },
      ]}
    >
      <div className="mb-3 rounded border border-border bg-muted/30 px-3 py-2 font-mono text-sm leading-relaxed break-words whitespace-pre-wrap">
        <span className="font-semibold text-muted-foreground">Prompt: </span>
        <span className="text-muted-foreground">{decode(prompt)}</span>
        <span>{decode(at.tokens.slice(prompt.length))}</span>
      </div>
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={360 / 280} narrowAspect={1.2} build={buildAcceptance} />
        <ResponsiveChart aspect={360 / 280} narrowAspect={1.2} build={buildCalls} />
      </div>
    </FigureFrame>
  )
}
