import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Choice,
} from 'omai-render/react'
import { fitRange } from 'omai-render/figure'

// Llama 2 7B dimensions: width, heads, head size, layers.
const D = 4096
const HEADS = 32
const DH = 128
const LAYERS = 32
const BYTES = 2 // fp16 or bf16 cache entries

type Config = {
  placement: 'post' | 'pre'
  norm: 'ln' | 'rms'
  ffn: 'relu' | 'swiglu'
  attn: 'mha' | 'gqa' | 'mqa'
  position: 'sinusoidal' | 'rope'
  bias: 'yes' | 'no'
}

const ORIGINAL: Config = {
  placement: 'post',
  norm: 'ln',
  ffn: 'relu',
  attn: 'mha',
  position: 'sinusoidal',
  bias: 'yes',
}
const MODERN: Config = { placement: 'pre', norm: 'rms', ffn: 'swiglu', attn: 'gqa', position: 'rope', bias: 'no' }

const kvHeads = (c: Config) => (c.attn === 'mha' ? HEADS : c.attn === 'gqa' ? 8 : 1)
const hidden = (c: Config) => (c.ffn === 'relu' ? 4 * D : 11008)

/** Weight and bias counts of one block, by part. */
function parts(c: Config) {
  const kv = kvHeads(c) * DH
  const f = hidden(c)
  const attention = 2 * D * D + 2 * D * kv
  const feedForward = (c.ffn === 'relu' ? 2 : 3) * D * f
  const norms = 2 * (c.norm === 'ln' ? 2 * D : D)
  const biases = c.bias === 'yes' ? D + 2 * kv + D + (c.ffn === 'relu' ? f : 2 * f) + D : 0
  return { attention, feedForward, norms, biases, total: attention + feedForward + norms + biases }
}

/** Matrix-product FLOPs for one new token at context n, in one block: 2 per weight plus 4nd for scores and values. */
const flops = (c: Config, n: number) => 2 * (parts(c).attention + parts(c).feedForward) + 4 * n * D
/** Key and value bytes cached per token across all layers. */
const kvBytes = (c: Config) => 2 * kvHeads(c) * DH * BYTES * LAYERS

const millions = (v: number) => `${(v / 1e6).toFixed(v < 1e6 ? 3 : 1)} M`
const CONTEXTS = Array.from({ length: 64 }, (_, i) => 512 * (i + 1))

type Key = keyof Config
type Option<K extends Key> = { value: Config[K]; label: string }
const CONTROLS: { [K in Key]: { label: string; options: Option<K>[] } } = {
  placement: {
    label: 'normalisation placement',
    options: [
      { value: 'post', label: 'post (2017)' },
      { value: 'pre', label: 'pre' },
    ],
  },
  norm: {
    label: 'normalisation',
    options: [
      { value: 'ln', label: 'LayerNorm (2017)' },
      { value: 'rms', label: 'RMSNorm' },
    ],
  },
  ffn: {
    label: 'feed-forward',
    options: [
      { value: 'relu', label: 'ReLU, $4d$ (2017)' },
      { value: 'swiglu', label: 'SwiGLU, 11008' },
    ],
  },
  attn: {
    label: 'key-value heads',
    options: [
      { value: 'mha', label: '32, MHA (2017)' },
      { value: 'gqa', label: '8, GQA' },
      { value: 'mqa', label: '1, MQA' },
    ],
  },
  position: {
    label: 'position',
    options: [
      { value: 'sinusoidal', label: 'sinusoidal (2017)' },
      { value: 'rope', label: 'RoPE' },
    ],
  },
  bias: {
    label: 'biases',
    options: [
      { value: 'yes', label: 'yes (2017)' },
      { value: 'no', label: 'no' },
    ],
  },
}

type Metric = 'flops' | 'kv'
const METRICS: { value: Metric; label: string }[] = [
  { value: 'kv', label: 'KV cache, GiB' },
  { value: 'flops', label: 'GFLOPs per token' },
]

/** The choice field for one component. */
function ComponentChoice<K extends Key>({
  part,
  value,
  onChange,
}: {
  part: K
  value: Config[K]
  onChange: (v: Config[K]) => void
}) {
  const c = CONTROLS[part]
  return <Choice label={c.label} value={value} options={c.options} onChange={onChange} />
}

/** Toggle each component of a d = 4096 decoder block between the 2017 choice and the modern one. */
export function BlockBuilder() {
  const tk = useTokens()
  const { values, set } = useParams({ ...MODERN, n: 4096, metric: 'kv' as Metric })
  const { placement, norm, ffn, attn, position, bias, n, metric } = values
  const config: Config = useMemo(
    () => ({ placement, norm, ffn, attn, position, bias }),
    [placement, norm, ffn, attn, position, bias],
  )
  const p = useMemo(() => parts(config), [config])
  const o = useMemo(() => parts(ORIGINAL), [])

  const series = useMemo(() => {
    const value = (c: Config, ctx: number) =>
      metric === 'kv' ? (kvBytes(c) * ctx) / 2 ** 30 : (LAYERS * flops(c, ctx)) / 1e9
    return {
      original: CONTEXTS.map((ctx) => value(ORIGINAL, ctx)),
      selected: CONTEXTS.map((ctx) => value(config, ctx)),
    }
  }, [config, metric])

  const rows: [string, number, number, string][] = [
    ['attention projections', o.attention, p.attention, `${kvHeads(config)} key-value heads of size ${DH}`],
    [
      'feed-forward',
      o.feedForward,
      p.feedForward,
      config.ffn === 'relu' ? 'two matrices, 16384 wide' : 'three matrices, 11008 wide',
    ],
    [
      'normalisation gains and shifts',
      o.norms,
      p.norms,
      config.norm === 'ln' ? '2 layer norms × 2d' : '2 RMSNorms × d',
    ],
    ['biases', o.biases, p.biases, config.bias === 'yes' ? 'every linear map' : 'none'],
    ['position', 0, 0, config.position === 'rope' ? 'rotates q and k in every layer' : 'added once to the input'],
  ]

  // Context lengths and costs start at zero: the range runs from 0 to the data's top, not a padded range rounded out
  // to whole ticks on both sides (which reached −10000 and −5 GiB).
  const xRange = useHeldRange(fitRange([0, ...CONTEXTS], [0, 1], 0, { nice: false }))
  const yRange = useHeldRange([0, 1.05 * Math.max(1e-9, ...series.original, ...series.selected)], metric)
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '2017 choices', x: CONTEXTS, y: series.original, dash: 'dashed', colour: tk.tab1 },
            { name: 'current selection', x: CONTEXTS, y: series.selected, colour: tk.tab0 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'context length $n$', limits: xRange },
          y: { label: metric === 'kv' ? 'KV cache per sequence (GiB)' : 'GFLOPs per new token', limits: yRange },
        },
      ),
    [series, metric, xRange, yRange, tk],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Decoder block builder"
      caption="A decoder block with width $d = 4096$, 32 query heads of size 128 and 32 layers, the dimensions of Llama 2 7B (which keeps 32 key-value heads; Llama 3 8B uses 8). Each control switches one component between the 2017 choice and the modern one. Parameters are per block. FLOPs count two per weight in the matrix products plus $4nd$ for the scores and the weighted sum of values when the new token attends to $n$ earlier tokens; normalisations, activations and rotations are elementwise and not counted. The KV cache stores one key and one value vector per key-value head per layer at 2 bytes per number. Placement and position change no count: their effects are on training stability and on how position enters."
      controls={
        <>
          <ComponentChoice part="placement" value={placement} onChange={(v) => set({ placement: v })} />
          <ComponentChoice part="norm" value={norm} onChange={(v) => set({ norm: v })} />
          <ComponentChoice part="ffn" value={ffn} onChange={(v) => set({ ffn: v })} />
          <ComponentChoice part="attn" value={attn} onChange={(v) => set({ attn: v })} />
          <ComponentChoice part="position" value={position} onChange={(v) => set({ position: v })} />
          <ComponentChoice part="bias" value={bias} onChange={(v) => set({ bias: v })} />
          <NumberField
            label="context $n$ (tokens)"
            value={n}
            onChange={(v) => set({ n: v })}
            min={512}
            max={32768}
            step={512}
            integer
            format={(v) => v.toFixed(0)}
          />
          <Choice label="plot" value={metric} options={METRICS} onChange={(v) => set({ metric: v })} />
        </>
      }
      readouts={[
        { label: 'parameters per block', value: millions(p.total) },
        { label: 'GFLOPs per token (32 blocks)', value: ((LAYERS * flops(config, n)) / 1e9).toFixed(2) },
        { label: 'KV cache per token', value: `${(kvBytes(config) / 1024).toFixed(0)} KiB` },
        { label: 'KV cache at $n$', value: `${((kvBytes(config) * n) / 2 ** 30).toFixed(2)} GiB` },
        { label: 'warmup', value: config.placement === 'post' ? 'required' : 'optional' },
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart aspect={720 / 260} narrowAspect={1.4} build={build} />
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead className="text-muted-foreground">
              <tr className="border-b">
                <th className="py-1 text-left font-normal">part of one block</th>
                <th className="py-1 text-right font-normal">2017</th>
                <th className="py-1 text-right font-normal">selected</th>
                <th className="py-1 pl-4 text-left font-normal">selected form</th>
              </tr>
            </thead>
            <tbody className="font-mono tabular-nums">
              {rows.map(([name, a, b, note]) => (
                <tr key={name} className="border-b border-border/50">
                  <td className="py-1 font-sans">{name}</td>
                  <td className="py-1 text-right">{millions(a)}</td>
                  <td className="py-1 text-right">{millions(b)}</td>
                  <td className="py-1 pl-4 font-sans text-muted-foreground">{note}</td>
                </tr>
              ))}
              <tr>
                <td className="py-1 font-sans">total</td>
                <td className="py-1 text-right">{millions(o.total)}</td>
                <td className="py-1 text-right">{millions(p.total)}</td>
                <td />
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </FigureFrame>
  )
}
