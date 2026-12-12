import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, usePlayback, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { segmentCurve } from '../../../_shared/axis-helpers'
import { beamTrace, greedyPath, lengthPenalty, MAX_STEPS, TOKENS } from '../_shared/beam-example'

const LOW = -7
const GREEDY = greedyPath()
const show = (tokens: readonly number[]) => (tokens.length ? tokens.map((i) => TOKENS[i] ?? '?').join(' ') : '(start)')

/** Beam search on the toy bigram model, step by step: every candidate scored, the kept ones and the pruned ones. */
export function BeamTree() {
  const t = useTokens()
  const { values, set } = useParams({ width: 2, alpha: 0 })
  const { width, alpha } = values

  const trace = useMemo(() => beamTrace(width, alpha), [width, alpha])
  const playback = usePlayback(trace.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [trace, pause, seek])
  const pos = Math.max(0, Math.min(playback.frame, trace.length - 1))
  const state = trace[pos]

  const view = useMemo(() => {
    const nodes = (state?.tree ?? []).filter((n) => n.score >= LOW)
    const at = new Map(nodes.map((n) => [n.id, n]))
    const edge = (keep: boolean) =>
      nodes
        .filter((n) => n.parent >= 0 && n.kept === keep && at.has(n.parent))
        .map((n) => ({
          from: [n.step - 1, at.get(n.parent)?.score ?? 0] as [number, number],
          to: [n.step, n.score] as [number, number],
        }))
    const best = new Set<number>()
    let node = state?.best?.finished ? (state.best.node ?? -1) : -1
    while (node >= 0) {
      best.add(node)
      node = at.get(node)?.parent ?? -1
    }
    return {
      pruned: nodes.filter((n) => !n.kept),
      live: nodes.filter((n) => n.kept && !n.finished),
      finished: nodes.filter((n) => n.kept && n.finished),
      prunedEdges: edge(false),
      keptEdges: edge(true),
      bestPath: nodes.filter((n) => best.has(n.id)).sort((a, b) => a.step - b.step),
    }
  }, [state])

  const greedy = useMemo(() => {
    const steps = GREEDY.logprobs.map((_, k) => k + 1).filter((k) => k <= pos)
    return { x: [0, ...steps], y: [0, ...steps.map((k) => (GREEDY.logprobs[k - 1] ?? 0) / lengthPenalty(k, alpha))] }
  }, [pos, alpha])

  const build = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = [
        lines([
          { name: 'pruned', ...segmentCurve(view.prunedEdges), colour: t.muted, width: 1, dash: 'dashed' },
          { name: 'kept', ...segmentCurve(view.keptEdges), colour: t.tab0, width: 1.5 },
          { name: 'greedy decoding', x: greedy.x, y: greedy.y, colour: t.tab2, width: 2, dash: 'dashed' },
        ]),
      ]
      if (view.bestPath.length)
        layers.push(
          lines([
            {
              name: 'best finished hypothesis',
              x: view.bestPath.map((n) => n.step),
              y: view.bestPath.map((n) => n.score),
              colour: t.fg,
              width: 2.5,
            },
          ]),
        )
      const sets = [
        { name: 'pruned candidate', nodes: view.pruned, colour: t.muted, size: 4, label: false },
        { name: 'kept hypothesis', nodes: view.live, colour: t.tab0, size: 7, label: true },
        { name: 'finished (ends with ⟨end⟩)', nodes: view.finished, colour: t.tab1, size: 8, label: true },
      ].filter((s) => s.nodes.length > 0)
      if (sets.length)
        layers.push(
          points(
            sets.map((s) => ({
              name: s.name,
              x: s.nodes.map((n) => n.step),
              y: s.nodes.map((n) => n.score),
              colour: s.colour,
              size: s.size,
              ...(s.label
                ? {
                    labels: s.nodes.map((n) => (n.step > 0 ? (TOKENS[n.token] ?? '') : 'start')),
                    labelPosition: 'top' as const,
                  }
                : {}),
            })),
          ),
        )
      return cartesian(layers, {
        figure: fig,
        x: { label: 'step (tokens generated)', limits: [-0.3, MAX_STEPS + 0.3], ticks: { interval: 1 } },
        y: { label: alpha > 0 ? 'score: log-probability / length penalty' : 'log-probability', limits: [LOW, 0.6] },
      })
    },
    [view, greedy, alpha, t],
  )

  const best = state?.best
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Beam search on a four-token bigram model"
      playback={playback}
      caption="The toy model of the worked example: tokens A, B, C and ⟨end⟩, which also starts the sequence. Each column is a step. Every live hypothesis is extended by all four tokens; the B best candidates by score are kept (blue) and the rest are pruned (grey, dashed). A candidate that ends with ⟨end⟩ is retired as finished (orange). The black line is the best finished hypothesis so far, and the green dashed line is greedy decoding. With B = 1 beam search is greedy decoding; with B = 2 it finds B C ⟨end⟩ (probability 0.192) where greedy finds A B C ⟨end⟩ (0.084). Raise B to 4 to keep A ⟨end⟩, which outranks the longer A B C ⟨end⟩ on raw log-probability; a length penalty α = 1 reverses that order. Candidates below a log-probability of −7 are not drawn."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="beam width B"
              value={width}
              onChange={(v) => set({ width: v })}
              min={1}
              max={4}
              step={1}
              integer
              ladder={[1, 2, 3, 4]}
              slider={false}
            />
            <NumberField
              label="length penalty α"
              value={alpha}
              onChange={(v) => set({ alpha: v })}
              min={0}
              max={2}
              step={0.1}
              ladder={[0, 0.6, 1]}
              slider={false}
            />
          </div>
          <Player controller={playback} stamp={(k) => `step ${k} of ${trace.length - 1}`} />
        </div>
      }
      readouts={[
        { label: 'best so far', value: best ? show(best.generated) : '(start)' },
        { label: 'its log-probability', value: formatNumber(best?.logprob ?? 0) },
        { label: 'its probability', value: formatNumber(Math.exp(best?.logprob ?? 0)) },
        {
          label: 'greedy result',
          value: `${show(GREEDY.tokens)} (${formatNumber(Math.exp(GREEDY.logprobs.at(-1) ?? 0))})`,
        },
        { label: 'finished hypotheses', value: String(state?.done.length ?? 0) },
      ]}
    >
      <ResponsiveChart aspect={720 / 340} narrowAspect={1.1} build={build} />
    </FigureFrame>
  )
}
