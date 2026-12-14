import { useCallback, useMemo } from 'react'
import { bars, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  decodeFlops,
  decodeStep,
  forwardFlops,
  kvBytesPerToken,
  MODELS,
  parameterCounts,
  prefillFlops,
  type TokenFlops,
  type TransformerShape,
  trainingFlops,
} from '../_shared/transformer-cost'

// The x axis of the lower chart is log10 of the context length, from 100 to 1,000,000 tokens.
const LOG_N = Array.from({ length: 161 }, (_, i) => 2 + i * 0.025)
const PRESETS = [...MODELS.map((m) => ({ value: m.id, label: m.label })), { value: 'custom', label: 'custom' }]
const ROWS = ['parameters', 'training FLOPs / token', 'prefill FLOPs / token', 'decode FLOPs / token']
const tokensLabel = (v: number) => {
  const n = 10 ** v
  return n >= 1e6 ? `${formatNumber(n / 1e6)}M` : n >= 1e3 ? `${formatNumber(n / 1e3)}k` : formatNumber(n)
}
const big = (v: number) =>
  v >= 1e12
    ? `${formatNumber(v / 1e12, { digits: 3 })} T`
    : v >= 1e9
      ? `${formatNumber(v / 1e9, { digits: 3 })} B`
      : `${formatNumber(v / 1e6, { digits: 3 })} M`
const bytes = (v: number) =>
  v >= 2 ** 30 ? `${formatNumber(v / 2 ** 30, { digits: 3 })} GiB` : `${formatNumber(v / 2 ** 10, { digits: 3 })} KiB`
const share = (parts: number[]) => {
  const total = parts.reduce((a, b) => a + b, 0)
  return parts.map((p) => (total > 0 ? p / total : 0))
}

/** Parameters and FLOPs per token of a decoder-only transformer, by component, and their growth with the context. */
export function CostCalculator() {
  const tk = useTokens()
  const first = MODELS[1] ?? MODELS[0]
  const { values, set } = useParams({
    preset: (first?.id ?? 'custom') as string,
    width: first?.width ?? 4096,
    layers: first?.layers ?? 32,
    heads: first?.heads ?? 32,
    kvHeads: first?.kvHeads ?? 32,
    ffnWidth: first?.ffnWidth ?? 11008,
    gated: (first?.gated ?? true) as boolean,
    vocabulary: first?.vocabulary ?? 32000,
    tied: (first?.tied ?? false) as boolean,
    logContext: Math.log10(8192),
    tokens: 1e12,
  })
  const { width, layers, ffnWidth, gated, vocabulary, tied } = values
  const heads = Math.max(1, Math.min(values.heads, width))
  const kvHeads = Math.max(1, Math.min(values.kvHeads, heads))
  const shape: TransformerShape = useMemo(
    () => ({ width, layers, heads, kvHeads, ffnWidth, gated, vocabulary, tied }),
    [width, layers, heads, kvHeads, ffnWidth, gated, vocabulary, tied],
  )
  const n = Math.round(10 ** values.logContext)
  const model = MODELS.find((m) => m.id === values.preset)
  const p = parameterCounts(shape)
  const train = trainingFlops(shape, n)
  const decode = decodeFlops(shape, n)
  const step = decodeStep(shape, { context: n, batch: 1 })
  // The weight FLOPs per token (2 per multiply-add) over the attention-score FLOPs per key: the context where they meet.
  const perKey = forwardFlops(shape, 1).scores
  const crossover = (decode.total - decode.scores) / perKey

  const rows = useMemo(() => {
    const flopRow = (f: TokenFlops) => share([0, f.projections, f.scores, f.feedForward, f.head, 0])
    const c = parameterCounts(shape)
    return [
      share([c.embedding, c.attention, 0, c.feedForward, c.head, c.norms]),
      flopRow(trainingFlops(shape, n)),
      flopRow(prefillFlops(shape, n)),
      flopRow(decodeFlops(shape, n)),
    ]
  }, [shape, n])
  const buildShares = useCallback(
    (fig: Figure) => {
      const parts = [
        { name: 'embedding', colour: tk.tab0 },
        { name: 'attention projections', colour: tk.tab1 },
        { name: 'attention scores', colour: tk.tab2 },
        { name: 'feed-forward', colour: tk.tab3 },
        { name: 'output head', colour: tk.tab4 },
        { name: 'norms', colour: tk.tab5 },
      ]
      return cartesian(
        [
          bars(
            ROWS,
            parts.map((part, i) => ({ ...part, values: rows.map((r) => r[i] ?? 0) })),
            { stacked: true, horizontal: true },
          ),
        ],
        {
          figure: fig,
          x: { label: 'share of the total', limits: [0, 1], format: 'percent' },
          y: { inverse: true },
        },
      )
    },
    [rows, tk],
  )

  const curves = useMemo(() => {
    const one = decodeFlops(shape, 1)
    const weights = LOG_N.map(() => (one.total - one.scores) / 1e9)
    const scores = LOG_N.map((ln) => decodeFlops(shape, 10 ** ln).scores / 1e9)
    return { weights, scores, total: weights.map((w, i) => w + (scores[i] ?? 0)) }
  }, [shape])

  const buildContext = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'weights: 2 FLOPs per weight', x: LOG_N, y: curves.weights, colour: tk.tab3 },
            { name: 'attention scores: $4Lnd$', x: LOG_N, y: curves.scores, colour: tk.tab2 },
            { name: 'total', x: LOG_N, y: curves.total, colour: tk.fg, dash: 'dashed' },
          ]),
          ...(crossover >= 100 && crossover <= 1e6
            ? [
                points([
                  {
                    name: 'scores equal the weight FLOPs',
                    x: [Math.log10(crossover)],
                    y: [(decode.total - decode.scores) / 1e9],
                    colour: tk.fg,
                    symbol: 'diamond',
                    size: 10,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'tokens in the cache, $n$', limits: [2, 6], ticks: { interval: 1 }, format: tokensLabel },
          y: { label: 'forward GFLOPs per decoded token', scale: 'log' },
        },
      ),
    [curves, crossover, decode, tk],
  )

  const pick = (id: string) => {
    const m = MODELS.find((x) => x.id === id)
    set(
      m
        ? {
            preset: id,
            width: m.width,
            layers: m.layers,
            heads: m.heads,
            kvHeads: m.kvHeads,
            ffnWidth: m.ffnWidth,
            gated: m.gated,
            vocabulary: m.vocabulary,
            tied: m.tied,
          }
        : { preset: id },
    )
  }
  const custom = (patch: Partial<typeof values>) => set({ ...patch, preset: 'custom' })

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Where the parameters and the FLOPs of a transformer go"
      purpose="Pick a model or set its sizes to see how its parameters and its FLOPs per token split between components, and how the attention term grows with the context."
      caption={`Top: the share of each component in the parameter count and in the FLOPs per token of training (forward and backward on sequences of $n$ tokens), prefill (the forward pass over a prompt of $n$ tokens) and decoding (one new token after $n$ cached ones). The embedding holds parameters but costs no FLOPs, since a lookup multiplies nothing; the attention scores cost FLOPs but hold no parameters. Bottom: forward FLOPs of one decoded token against the number of cached tokens $n$. The weight term, two FLOPs per weight that multiplies the token, is flat; the score term, $4Lnd$, grows linearly in $n$ and passes it at the diamond, near ${tokensLabel(Math.log10(Math.max(1, crossover)))} tokens for this model. Counts leave out biases, positional tables and element-wise operations. Drag the vertical line to change $n$; the readouts use the training tokens $D$ and the published size of the chosen model.`}
      controls={
        <>
          <Select label="model" value={values.preset} options={PRESETS} onChange={pick} />
          <NumberField
            label="width d"
            value={values.width}
            onChange={(v) => custom({ width: v })}
            min={64}
            max={32768}
            step={64}
            integer
            ladder={[768, 2048, 4096, 8192, 12288]}
          />
          <NumberField
            label="blocks L"
            value={values.layers}
            onChange={(v) => custom({ layers: v })}
            min={1}
            max={256}
            step={1}
            integer
            ladder={[12, 24, 32, 80, 96]}
          />
          <NumberField
            label="query heads h"
            value={values.heads}
            onChange={(v) => custom({ heads: v })}
            min={1}
            max={256}
            step={1}
            integer
            ladder={[8, 12, 32, 64, 96]}
          />
          <NumberField
            label="key-value heads g"
            value={values.kvHeads}
            onChange={(v) => custom({ kvHeads: v })}
            min={1}
            max={256}
            step={1}
            integer
            ladder={[1, 4, 8, 32]}
          />
          <NumberField
            label="feed-forward width f"
            value={values.ffnWidth}
            onChange={(v) => custom({ ffnWidth: v })}
            min={64}
            max={131072}
            step={64}
            integer
            ladder={[3072, 11008, 14336, 49152]}
          />
          <NumberField
            label="vocabulary V"
            value={values.vocabulary}
            onChange={(v) => custom({ vocabulary: v })}
            min={256}
            max={1000000}
            step={1}
            integer
            ladder={[32000, 50257, 128256, 256000]}
          />
          <NumberField
            label="training tokens D"
            value={values.tokens}
            onChange={(v) => set({ tokens: v })}
            min={1e9}
            max={1e14}
            log
            ladder={[3e11, 1e12, 2e12, 1.5e13]}
          />
          <Toggle label="gated feed-forward (3 matrices)" value={values.gated} onChange={(v) => custom({ gated: v })} />
          <Toggle label="tied embedding and head" value={values.tied} onChange={(v) => custom({ tied: v })} />
        </>
      }
      readouts={[
        { label: 'parameters', value: big(p.total) },
        ...(model ? [{ label: `${model.label}, published`, value: big(model.published) }] : []),
        { label: 'non-embedding N', value: big(p.nonEmbedding) },
        { label: 'context n', value: formatNumber(n) },
        { label: '6ND, total parameters', value: `${formatNumber(6 * p.total * values.tokens, { digits: 3 })} FLOPs` },
        {
          label: 'counted, sequences of n',
          value: `${formatNumber(train.total * values.tokens, { digits: 3 })} FLOPs`,
        },
        { label: 'KV cache per token (bf16)', value: bytes(kvBytesPerToken(shape)) },
        { label: 'KV cache at n', value: bytes(n * kvBytesPerToken(shape)) },
        {
          label: 'decode, batch 1, H100',
          value: `${formatNumber(step.stepTime * 1e3, { digits: 3 })} ms (${step.bound}-bound)`,
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 220} narrowAspect={1.2} build={buildShares} />
      <ResponsiveChart
        className="mt-4"
        aspect={720 / 260}
        narrowAspect={1.3}
        build={buildContext}
        overlay={
          <DraggableLine
            axis="x"
            value={values.logContext}
            onChange={(v) => set({ logContext: Math.min(6, Math.max(2, v)) })}
            min={2}
            max={6}
            step={0.01}
            label="context $n$"
            colour={tk.tab6}
          />
        }
      />
    </FigureFrame>
  )
}
