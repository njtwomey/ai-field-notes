import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { maskRate, unmaskTrace, type MaskSchedule, type RevealOrder } from '../_shared/masked-diffusion'

const WORDS = ['the', 'old', 'cat', 'slept', 'on', 'the', 'warm', 'mat', 'by', 'the', 'open', 'door']
// A planted confidence: short function words are easy to guess, content words hard; a revealed neighbour helps.
const BASE = [0.9, 0.35, 0.3, 0.3, 0.8, 0.9, 0.35, 0.4, 0.8, 0.9, 0.35, 0.4]
const confidence = (i: number, open: readonly boolean[]) =>
  (BASE[i] ?? 0) + 0.25 * ((open[i - 1] ? 1 : 0) + (open[i + 1] ? 1 : 0))
const SCHEDULES: { value: MaskSchedule; label: string }[] = [
  { value: 'linear', label: 'linear: $m(t) = t$' },
  { value: 'cosine', label: 'cosine: $m(t) = \\sin(\\pi t/2)$' },
]
const ORDERS: { value: RevealOrder; label: string }[] = [
  { value: 'random', label: 'random positions' },
  { value: 'confidence', label: 'most confident first' },
]
const MASK = '▢'

/**
 * Parallel unmasking of a twelve-token sentence. Row k shows the sequence after k of K steps: masked positions are
 * boxes, tokens revealed at this step are highlighted. The number of tokens revealed per step follows the mask
 * schedule; which ones are revealed is random or by a planted confidence. The "model" always predicts the true token.
 */
export function UnmaskingSampler() {
  const t = useTokens()
  const { values, set } = useParams({
    steps: 6,
    schedule: 'cosine' as MaskSchedule,
    order: 'random' as RevealOrder,
    seed: 1,
  })
  const trace = useMemo(
    () =>
      unmaskTrace(WORDS.length, {
        schedule: values.schedule,
        steps: values.steps,
        order: values.order,
        confidence,
        seed: values.seed,
      }),
    [values.schedule, values.steps, values.order, values.seed],
  )

  const playback = usePlayback(values.steps + 1, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [trace, pause, seek])
  const k = Math.min(playback.frame, values.steps)

  const grid = useMemo(() => {
    const old = { x: [] as number[], y: [] as number[], labels: [] as string[] }
    const fresh = { x: [] as number[], y: [] as number[], labels: [] as string[] }
    const masked = { x: [] as number[], y: [] as number[], labels: [] as string[] }
    for (let row = 0; row <= k; row++)
      WORDS.forEach((word, i) => {
        const at = trace.revealedAt[i] ?? 0
        const target = at === 0 || at > row ? masked : at === row ? fresh : old
        target.x.push(i)
        target.y.push(row)
        target.labels.push(target === masked ? MASK : word)
      })
    return { old, fresh, masked }
  }, [trace, k])

  const buildGrid = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points(
            [
              {
                name: 'masked',
                ...grid.masked,
                colour: t.muted,
                symbol: 'none',
                labelPosition: 'inside' as const,
                labelColour: t.muted,
              },
              {
                name: 'revealed earlier',
                ...grid.old,
                colour: t.fg,
                symbol: 'none',
                labelPosition: 'inside' as const,
                labelColour: t.fg,
              },
              {
                name: 'revealed at this step',
                ...grid.fresh,
                colour: t.tab0,
                symbol: 'none',
                labelPosition: 'inside' as const,
                labelColour: t.tab0,
                labelWeight: 'bold' as const,
              },
            ].filter((s) => s.x.length > 0),
          ),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'position', limits: [-0.6, WORDS.length - 0.4], ticks: { interval: 1 } },
          y: { label: 'step $k$', limits: [-0.6, values.steps + 0.6], inverse: true, ticks: { interval: 1 } },
        },
      ),
    [grid, values.steps, t],
  )

  const curves = useMemo(() => {
    const ks = Array.from({ length: values.steps + 1 }, (_, i) => i)
    return {
      ks,
      linear: ks.map((i) => WORDS.length * maskRate('linear', 1 - i / values.steps)),
      cosine: ks.map((i) => WORDS.length * maskRate('cosine', 1 - i / values.steps)),
    }
  }, [values.steps])
  const buildCount = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$L\\,m(t)$, linear', x: curves.ks, y: curves.linear, colour: t.tab1, dash: 'dashed' },
            { name: '$L\\,m(t)$, cosine', x: curves.ks, y: curves.cosine, colour: t.tab2, dash: 'dashed' },
            { name: 'masked in this run', x: curves.ks, y: trace.masked, colour: t.fg, step: 'end', width: 2 },
          ]),
          points([{ name: 'now', x: [k], y: [trace.masked[k] ?? 0], colour: t.fg, symbol: 'diamond', size: 9 }]),
        ],
        {
          figure: fig,
          x: { label: 'step $k$', limits: [0, values.steps] },
          y: { label: 'masked tokens', limits: [0, WORDS.length] },
        },
      ),
    [curves, trace, k, values.steps, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={playback}
      title="Parallel unmasking of a sentence"
      caption="A masked diffusion sampler starts from twelve masks (row 0) and runs $K$ steps from $t = 1$ to $t = 0$; play the steps from row 0. Between times $t$ and $s$ it reveals $L(m(t) - m(s))$ tokens in expectation; here that number is rounded so that each step reveals at least one. Words in bold blue are revealed at the current step. The linear schedule reveals tokens at an even rate; the cosine schedule reveals few early, when nothing is known, and many late, when most of the context is in place. With 'most confident first' the planted confidences reveal the easy function words first and the content words between revealed neighbours later, as MaskGIT and LLaDA-style low-confidence remasking do. The model here is an oracle that always predicts the right word: the figure shows the order and the number of tokens per step, not a learned prediction. Right: masked tokens after each step in this run (ink, diamond at the step played) against $L\,m(t)$ for the linear (orange, dashed) and cosine (green, dashed) schedules."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <NumberField
              label="steps $K$"
              value={values.steps}
              onChange={(v) => set({ steps: v })}
              min={1}
              max={12}
              step={1}
              integer
            />
            <Select
              label="mask schedule"
              width="auto"
              value={values.schedule}
              options={SCHEDULES}
              onChange={(v) => set({ schedule: v })}
            />
            <Select
              label="reveal order"
              width="auto"
              value={values.order}
              options={ORDERS}
              onChange={(v) => set({ order: v })}
            />
            <NumberField
              label="seed"
              value={values.seed}
              onChange={(v) => set({ seed: v })}
              min={0}
              max={99}
              step={1}
              integer
            />
          </div>
          <Player controller={playback} stamp={(f) => `step ${Math.min(f, values.steps)} of ${values.steps}`} />
        </div>
      }
      readouts={[
        {
          label: 'tokens per step',
          value: trace.masked
            .slice(1)
            .map((m, i) => (trace.masked[i] ?? 0) - m)
            .join(', '),
        },
        { label: 'network calls', value: String(values.steps) },
        { label: 'left-to-right decoding would need', value: `${WORDS.length} calls` },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart className="min-w-0 md:col-span-2" aspect={720 / 360} narrowAspect={1.1} build={buildGrid} />
        <ResponsiveChart className="min-w-0" aspect={1} build={buildCount} />
      </div>
    </FigureFrame>
  )
}
