import { useCallback, useMemo } from 'react'
import { cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

type Family = 'openai' | 'meta' | 'other'
type Quantity = 'params' | 'tokens' | 'compute' | 'ratio' | 'context'

/** A published decoder-only model; null where the paper does not give the number. */
interface Model {
  readonly id: string
  readonly label: string
  readonly family: Family
  /** Release, as a decimal year. */
  readonly date: number
  /** Total parameters. */
  readonly params: number
  /** Parameters used per token (differs from the total in a mixture of experts). */
  readonly active: number
  readonly layers: number | null
  readonly width: number | null
  /** Longest context the released model reads, in tokens. */
  readonly context: number | null
  /** Pre-training tokens. */
  readonly tokens: number | null
  readonly changes: string
}

const MODELS: readonly Model[] = [
  {
    id: 'gpt',
    label: 'GPT',
    family: 'openai',
    date: 2018.45,
    params: 117e6,
    active: 117e6,
    layers: 12,
    width: 768,
    context: 512,
    tokens: null,
    changes: 'the 2017 decoder without cross-attention; learned positions; GELU; fine-tuned per task',
  },
  {
    id: 'gpt2',
    label: 'GPT-2',
    family: 'openai',
    date: 2019.12,
    params: 1.5e9,
    active: 1.5e9,
    layers: 48,
    width: 1600,
    context: 1024,
    tokens: null,
    changes: 'pre-norm and a final norm; residual weights scaled at initialisation; tasks from prompts',
  },
  {
    id: 'gpt3',
    label: 'GPT-3',
    family: 'openai',
    date: 2020.41,
    params: 175e9,
    active: 175e9,
    layers: 96,
    width: 12288,
    context: 2048,
    tokens: 300e9,
    changes: 'GPT-2 scaled up, with alternating dense and locally banded sparse attention; in-context learning',
  },
  {
    id: 'chinchilla',
    label: 'Chinchilla',
    family: 'other',
    date: 2022.21,
    params: 70e9,
    active: 70e9,
    layers: 80,
    width: 8192,
    context: null,
    tokens: 1.4e12,
    changes: 'a smaller model trained on more tokens: about 20 tokens per parameter',
  },
  {
    id: 'palm',
    label: 'PaLM',
    family: 'other',
    date: 2022.26,
    params: 540e9,
    active: 540e9,
    layers: 118,
    width: 18432,
    context: 2048,
    tokens: 780e9,
    changes: 'SwiGLU, attention and feed-forward in parallel, multi-query attention, rotary positions',
  },
  {
    id: 'llama',
    label: 'LLaMA 65B',
    family: 'meta',
    date: 2023.15,
    params: 65.2e9,
    active: 65.2e9,
    layers: 80,
    width: 8192,
    context: 2048,
    tokens: 1.4e12,
    changes: 'RMSNorm, SwiGLU and rotary positions; trained on public data only',
  },
  {
    id: 'llama2',
    label: 'Llama 2 70B',
    family: 'meta',
    date: 2023.55,
    params: 70e9,
    active: 70e9,
    layers: null,
    width: null,
    context: 4096,
    tokens: 2e12,
    changes: 'grouped-query attention in the 34B and 70B models; twice the context',
  },
  {
    id: 'mistral',
    label: 'Mistral 7B',
    family: 'other',
    date: 2023.78,
    params: 7e9,
    active: 7e9,
    layers: 32,
    width: 4096,
    context: 8192,
    tokens: null,
    changes: 'grouped-query attention with 8 key-value heads; sliding-window attention of 4,096 tokens',
  },
  {
    id: 'llama3',
    label: 'Llama 3 405B',
    family: 'meta',
    date: 2024.56,
    params: 405e9,
    active: 405e9,
    layers: 126,
    width: 16384,
    context: 131072,
    tokens: 15.6e12,
    changes: '8 key-value heads, a 128,000-token vocabulary, context extended from 8K to 128K in stages',
  },
  {
    id: 'deepseek3',
    label: 'DeepSeek-V3',
    family: 'other',
    date: 2024.97,
    params: 671e9,
    active: 37e9,
    layers: 61,
    width: 7168,
    context: 131072,
    tokens: 14.8e12,
    changes: 'mixture of experts with 37B of 671B parameters active per token; latent attention for a small KV cache',
  },
]

const QUANTITIES: { value: Quantity; label: string }[] = [
  { value: 'params', label: 'parameters' },
  { value: 'tokens', label: 'training tokens' },
  { value: 'compute', label: 'training compute, $6ND$' },
  { value: 'ratio', label: 'tokens per parameter' },
  { value: 'context', label: 'context length' },
]
type Side = 'right' | 'left' | 'bottom'
/**
 * Where each model's name sits against its dot: right by default; below for LLaMA 65B (Chinchilla's name runs up to
 * it and Llama 2 70B sits beside it) and DeepSeek-V3 (at the right edge, level with Llama 3 405B in tokens and
 * context), left for Llama 3 405B.
 */
const LABEL_SIDE: Partial<Record<string, Side>> = { llama: 'bottom', llama3: 'left', deepseek3: 'bottom' }
const SIDES: readonly Side[] = ['right', 'left', 'bottom']

const FAMILY_NAMES: Record<Family, string> = {
  openai: 'OpenAI',
  meta: 'Meta',
  other: 'DeepMind, Google, Mistral, DeepSeek',
}

/** The value of a quantity for a model, or null where it is not published. N is the active parameter count. */
function valueOf(m: Model, q: Quantity): number | null {
  if (q === 'params') return m.params
  if (q === 'tokens') return m.tokens
  if (q === 'compute') return m.tokens === null ? null : 6 * m.active * m.tokens
  if (q === 'ratio') return m.tokens === null ? null : m.tokens / m.active
  return m.context
}

const SUPERSCRIPT = '⁰¹²³⁴⁵⁶⁷⁸⁹'
function sci(v: number): string {
  const e = Math.floor(Math.log10(v))
  if (e < 4) return formatNumber(v, { digits: 3 })
  const power = [...String(e)].map((d) => SUPERSCRIPT[Number(d)] ?? d).join('')
  return `${(v / 10 ** e).toFixed(2)} × 10${power}`
}

/** Size, data, compute and context of decoder-only models from GPT to DeepSeek-V3. */
export function DecoderLineage() {
  const t = useTokens()
  const { values, set } = useParams({ quantity: 'params' as Quantity, model: 'gpt3' })
  const colour: Record<Family, string> = useMemo(() => ({ openai: t.tab0, meta: t.tab1, other: t.tab2 }), [t])
  const chosen = MODELS.find((m) => m.id === values.model) ?? MODELS[0]
  const build = useCallback(
    (fig: Figure) => {
      const families: Family[] = ['openai', 'meta', 'other']
      const sets = families
        .map((f) => {
          const ms = MODELS.filter((m) => m.family === f && valueOf(m, values.quantity) !== null)
          return {
            name: FAMILY_NAMES[f],
            x: ms.map((m) => m.date),
            y: ms.map((m) => valueOf(m, values.quantity) ?? 1),
            colour: colour[f],
            size: 9,
          }
        })
        .filter((s) => s.x.length > 0)
      const shown = MODELS.filter((m) => valueOf(m, values.quantity) !== null)
      const names = SIDES.flatMap((side) => {
        const ms = shown.filter((m) => (LABEL_SIDE[m.id] ?? 'right') === side)
        return ms.length === 0
          ? []
          : [
              {
                x: ms.map((m) => m.date),
                y: ms.map((m) => valueOf(m, values.quantity) ?? 1),
                labels: ms.map((m) => m.label),
                labelPosition: side,
                symbol: 'none',
              },
            ]
      })
      const v = chosen === undefined ? null : valueOf(chosen, values.quantity)
      return cartesian(
        [
          points(sets),
          points(names),
          ...(chosen !== undefined && v !== null
            ? [points([{ name: 'chosen model', x: [chosen.date], y: [v], colour: t.fg, symbol: 'diamond', size: 14 }])]
            : []),
        ],
        {
          figure: fig,
          x: {
            label: 'release',
            limits: [2018, 2025.5],
            ticks: { interval: 1 },
            format: (y: number) => String(Math.round(y)),
          },
          y: { label: QUANTITIES.find((q) => q.value === values.quantity)?.label ?? '', scale: 'log' },
        },
      )
    },
    [values.quantity, chosen, colour, t],
  )
  const missing = MODELS.filter((m) => valueOf(m, values.quantity) === null).map((m) => m.label)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Decoder-only models from GPT to DeepSeek-V3"
      purpose="Switch the quantity on the vertical axis to follow how size, data, compute and context grew, and pick a model to read its shape and its changes to the block."
      caption={`Ten decoder-only language models by release date, on a log scale, with the numbers their papers give. Parameters grew about 4,600-fold from GPT to PaLM, then stopped growing while training tokens kept rising: Chinchilla showed that a 70B model trained on 1.4T tokens beats larger models trained on fewer, and tokens per parameter rose from under 2 for GPT-3 to 20 and beyond. Training compute is $6ND$, with $D$ the training tokens and $N$ the parameters each token uses: for DeepSeek-V3, a mixture of experts, 37B of its 671B. Context grew from 512 tokens to 128K. The architecture changed little: the readouts list what each model changed in the block.${missing.length > 0 ? ` Not shown, because the paper does not give the number: ${missing.join(', ')}.` : ''}`}
      controls={
        <>
          <Select
            label="vertical axis"
            value={values.quantity}
            options={QUANTITIES}
            onChange={(v) => set({ quantity: v })}
          />
          <Select
            label="model"
            value={values.model}
            options={MODELS.map((m) => ({ value: m.id, label: m.label }))}
            onChange={(v) => set({ model: v })}
          />
        </>
      }
      readouts={
        chosen === undefined
          ? []
          : [
              {
                label: 'parameters',
                value:
                  chosen.active === chosen.params
                    ? sci(chosen.params)
                    : `${sci(chosen.params)} (${sci(chosen.active)} active)`,
              },
              {
                label: 'blocks, width',
                value: chosen.layers === null ? 'not given' : `${chosen.layers}, ${formatNumber(chosen.width ?? 0)}`,
              },
              { label: 'context', value: chosen.context === null ? 'not given' : formatNumber(chosen.context) },
              { label: 'training tokens', value: chosen.tokens === null ? 'not given' : sci(chosen.tokens) },
              {
                label: '$6ND$',
                value: chosen.tokens === null ? 'not given' : `${sci(6 * chosen.active * chosen.tokens)} FLOPs`,
              },
              { label: 'what changed', value: chosen.changes },
            ]
      }
    >
      <ResponsiveChart aspect={720 / 300} narrowAspect={1.1} build={build} />
    </FigureFrame>
  )
}
