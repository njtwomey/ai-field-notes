/**
 * Specimens of attention on omai-engine: multi-head self-attention over an editable sentence under each positional
 * scheme and mask (composed from `linear`, `applyRotary`, `alibiBias` and `attention`), RoPE's rotation and its
 * rescalings, ALiBi's slopes against T5's buckets, the key–value cache of each attention layout, and a tiled pass with
 * the online softmax. Where omai has no method (T5 buckets, NTK-aware and YaRN rescaling, the cache sizes, the tiled
 * pass) the figure composes it in `compute.ts`.
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  alibiBias,
  alibiSlopes,
  applyRotary,
  attention,
  linear,
  MultiheadAttention,
  rotaryAngles,
  sinusoidalPositions,
  type RotaryAngles,
} from 'omai-engine/nn'
import { keyFromPath, normal } from 'omai-engine/random'
import {
  add,
  mul,
  reshape,
  sliceAxis,
  swapaxes,
  tensor,
  toArray,
  toFlat,
  type Tensor,
  type Value,
} from 'omai-engine/tensor'
import { slot } from '@lab/kit/plot/data'
import { annotations, bars, cartesian, heatmap, lines, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { AttentionView, attentionReadouts } from '../../_shared/attention-view'
import { flashAttentionSteps, kvCacheSize, ropeFrequencies, t5Bucket, type RopeScaling } from './compute'

const fmt = (v: number | undefined) => (v !== undefined && Number.isFinite(v) ? formatNumber(v) : '—')
const range = (n: number) => Array.from({ length: n }, (_, i) => i)
const dotOf = (a: readonly number[], b: readonly number[]) => a.reduce((acc, x, j) => acc + x * (b[j] ?? 0), 0)

// ---------------------------------------------------------------------------------------------------------------------
// 1. Attention over an editable sequence: positional schemes and masks.

const D = 16
const HEADS = 2
const HD = D / HEADS
type Scheme = 'none' | 'sinusoidal' | 'learned' | 'rope' | 'alibi' | 't5'
type MaskKind = 'none' | 'causal' | 'window' | 'padding'
const SCHEMES: { value: Scheme; label: string }[] = [
  { value: 'none', label: 'none (NoPE)' },
  { value: 'sinusoidal', label: 'sinusoidal' },
  { value: 'learned', label: 'learned' },
  { value: 'rope', label: 'RoPE' },
  { value: 'alibi', label: 'ALiBi' },
  { value: 't5', label: 'T5 bias' },
]
const MASKS: { value: MaskKind; label: string }[] = [
  { value: 'none', label: 'none (bidirectional)' },
  { value: 'causal', label: 'causal' },
  { value: 'window', label: 'sliding window' },
  { value: 'padding', label: 'padding (last 2)' },
]

/** A fixed vector per word, so a repeated word has the same embedding wherever it sits. */
const embeddingOf = (word: string): number[] => Array.from(toFlat(normal(keyFromPath(0, 'word', word), [D])))
/** The layer's projections (fixed random) and the tables of the learned positions and T5's bias. */
const LAYER = new MultiheadAttention(D, HEADS, { key: keyFromPath(0, 'attention-page') })
const PROJ = LAYER.projections(LAYER.params)
const LEARNED = normal(keyFromPath(0, 'learned-positions'), [16, D])
const T5_TABLE = toArray(mul(normal(keyFromPath(0, 't5-table'), [32, HEADS]), 1.5)) as number[][]

/** [T, D] to [H, T, HD]. */
const heads = (x: Value, T: number) => swapaxes(reshape(x, [T, HEADS, HD]), 0, 1)

export function AttentionPositionsSpecimen() {
  const [text, setText] = useState('the cat sat on the mat and the cat slept')
  const { values: v, set } = useParams({
    scheme: 'none' as Scheme,
    base: 100,
    mask: 'none' as MaskKind,
    window: 3,
    sharpness: 3,
  })
  const { scheme, base, mask: maskKind, window, sharpness } = v
  const words = useMemo(() => {
    const w = text.trim().split(/\s+/).filter(Boolean).slice(0, 12)
    return w.length ? w : ['∅']
  }, [text])
  const T = words.length
  const causal = maskKind === 'causal' || maskKind === 'window'
  /** Where each query may attend (true), as drawn. */
  const allowed = useMemo(
    () =>
      range(T).map((i) =>
        range(T).map((j) =>
          maskKind === 'causal'
            ? j <= i
            : maskKind === 'window'
              ? j <= i && i - j < window
              : maskKind === 'padding'
                ? j < Math.max(1, T - 2)
                : true,
        ),
      ),
    [T, maskKind, window],
  )
  const weights = useMemo(() => {
    let x: Value = tensor(words.map(embeddingOf))
    if (scheme === 'sinusoidal') x = add(x, sinusoidalPositions(T, D))
    if (scheme === 'learned') x = add(x, sliceAxis(LEARNED, 0, 0, T))
    const qkv = linear(x, PROJ.inProjWeight ?? [[0]], PROJ.inProjBias)
    let q = heads(sliceAxis(qkv, -1, 0, D), T)
    let k = heads(sliceAxis(qkv, -1, D, 2 * D), T)
    const val = heads(sliceAxis(qkv, -1, 2 * D, 3 * D), T)
    if (scheme === 'rope') {
      const angles = rotaryAngles(T, HD, { base })
      q = applyRotary(q, angles)
      k = applyRotary(k, angles)
    }
    const bias =
      scheme === 'alibi'
        ? alibiBias(HEADS, T, T, causal)
        : scheme === 't5'
          ? tensor(
              range(HEADS).map((h) =>
                range(T).map((i) =>
                  range(T).map(
                    (j) =>
                      T5_TABLE[t5Bucket(j - i, { buckets: 32, maxDistance: 128, bidirectional: !causal })]?.[h] ?? 0,
                  ),
                ),
              ),
            )
          : undefined
    const r = attention(q, k, val, {
      scale: sharpness / Math.sqrt(HD),
      ...(causal ? { causal: true } : {}),
      ...(maskKind === 'window' ? { window } : {}),
      ...(maskKind === 'padding' ? { mask: tensor(allowed, { dtype: 'bool' }) } : {}),
      ...(bias === undefined ? {} : { bias }),
    })
    return toArray(r.weights) as number[][][]
  }, [words, T, scheme, base, causal, maskKind, window, sharpness, allowed])
  // Repeated words: with no positions and no mask, attention cannot tell their rows apart.
  const repeat = useMemo(() => {
    let worst = -1
    words.forEach((a, i) =>
      words.forEach((b, j) => {
        if (j <= i || a !== b) return
        for (const head of weights)
          for (let c = 0; c < T; c++) worst = Math.max(worst, Math.abs((head[i]?.[c] ?? 0) - (head[j]?.[c] ?? 0)))
      }),
    )
    return worst
  }, [weights, words, T])
  const [focus, setFocus] = useState(0)
  const at = Math.min(focus, T - 1)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Attention, masks and positions"
      purpose="Self-attention sees a set, not a sequence: without positions a repeated word gets the same row of weights wherever it sits; a positional scheme breaks the tie, and a mask decides which keys each query may see."
      controls={
        <div className="flex w-full flex-col gap-3">
          <label className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
            sequence (edit)
            <input
              value={text}
              onChange={(e) => setText(e.target.value)}
              className="h-8 max-w-md flex-1 rounded-md border border-input bg-background px-2 font-mono text-sm text-foreground"
              aria-label="sequence"
            />
          </label>
          <ControlPanel title="1 · positions" columns={2}>
            <Select label="scheme" value={scheme} options={SCHEMES} onChange={(s) => set({ scheme: s })} />
            {scheme === 'rope' && (
              <NumberField
                label="RoPE base"
                value={base}
                onChange={(b) => set({ base: b })}
                min={10}
                max={10000}
                step={10}
                log
              />
            )}
          </ControlPanel>
          <ControlPanel title="2 · mask" columns={2}>
            <Select label="mask" value={maskKind} options={MASKS} onChange={(m) => set({ mask: m })} />
            {maskKind === 'window' && (
              <NumberField
                label="window"
                value={window}
                onChange={(w) => set({ window: w })}
                min={1}
                max={6}
                step={1}
                integer
              />
            )}
          </ControlPanel>
          <ControlPanel title="3 · reveal">
            <NumberField
              label="score scale (× 1/√d)"
              value={sharpness}
              onChange={(s) => set({ sharpness: s })}
              min={0.5}
              max={6}
              step={0.1}
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'tokens', value: String(T) },
        {
          label: 'largest difference between rows of a repeated word',
          value: repeat < 0 ? 'no repeated word' : fmt(repeat),
        },
        ...attentionReadouts(words, weights, at),
      ]}
      caption="omai-engine attention (2 heads, d = 16) on the projections of a MultiheadAttention layer with its seeded initial weights, over fixed random word embeddings. Sinusoidal and learned positions are added to the embeddings; RoPE rotates queries and keys (applyRotary); ALiBi (alibiBias) and T5 (a learned scalar per relative-position bucket, composed here) add a bias per head to the scores. Crossed cells are hidden by the mask. Hover or click a query token to see its row. With the scheme at none and no mask, the two rows of “the” and of “cat” coincide."
    >
      <AttentionView tokens={words} weights={weights} allowed={allowed} focus={at} onFocus={setFocus} />
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. RoPE: rotation of one coordinate pair, the score against the offset, and the frequencies under rescaling.

const ROPE_D = 32
const SCALINGS: { value: RopeScaling; label: string }[] = [
  { value: 'none', label: 'none' },
  { value: 'linear', label: 'position interpolation' },
  { value: 'ntk', label: 'NTK-aware' },
  { value: 'yarn', label: 'YaRN' },
]
const ROPE_Q = normal(keyFromPath(0, 'rope-q'), [1, ROPE_D])
const ROPE_K = normal(keyFromPath(0, 'rope-k'), [1, ROPE_D])

/** The rotation angles of positions under frequencies θ: rotaryAngles where it covers the rescaling, else built from θ. */
function anglesOf(positions: readonly number[], base: number, scaling: RopeScaling, factor: number): RotaryAngles {
  if (scaling === 'none' || scaling === 'linear')
    return rotaryAngles(positions.length, ROPE_D, {
      base,
      positions,
      ...(scaling === 'linear' ? { scale: factor } : {}),
    })
  if (scaling === 'ntk')
    return rotaryAngles(positions.length, ROPE_D, { base: base * factor ** (ROPE_D / (ROPE_D - 2)), positions })
  const theta = ropeFrequencies(ROPE_D, base, scaling, factor)
  return {
    cos: tensor(positions.map((p) => theta.map((th) => Math.cos(p * th)))),
    sin: tensor(positions.map((p) => theta.map((th) => Math.sin(p * th)))),
  }
}

export function RopeSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ p: 12, s: 4, i: 1, base: 10000, kind: 'none' as RopeScaling, factor: 4 })
  const { p, s, i, base, kind, factor } = v
  const rotate = useCallback(
    (x: Tensor, positions: readonly number[]) =>
      toArray(applyRotary(x, anglesOf(positions, base, kind, factor))) as number[][],
    [base, kind, factor],
  )
  const rotated = useMemo(() => {
    const qp = rotate(ROPE_Q, [p])[0] ?? []
    const ks = rotate(ROPE_K, [s])[0] ?? []
    const h = ROPE_D / 2
    return { q: [qp[i] ?? 0, qp[i + h] ?? 0] as const, k: [ks[i] ?? 0, ks[i + h] ?? 0] as const, score: dotOf(qp, ks) }
  }, [rotate, p, s, i])
  const shifted = useMemo(
    () => dotOf(rotate(ROPE_Q, [p + 10])[0] ?? [], rotate(ROPE_K, [s + 10])[0] ?? []),
    [rotate, p, s],
  )
  const offsets = useMemo(() => range(161).map((o) => o - 80), [])
  // q at position 80 + o against k at 80, for offsets o = −80 … 80.
  const scoreCurve = useMemo(() => {
    const qv = Array.from(toFlat(ROPE_Q))
    const qs = rotate(
      tensor(offsets.map(() => qv)),
      offsets.map((o) => 80 + o),
    )
    const k80 = rotate(ROPE_K, [80])[0] ?? []
    return qs.map((row) => dotOf(row, k80))
  }, [rotate, offsets])
  const freqs = useMemo(
    () => ({ plain: ropeFrequencies(ROPE_D, base, 'none', 1), scaled: ropeFrequencies(ROPE_D, base, kind, factor) }),
    [base, kind, factor],
  )
  const theta = freqs.scaled[i] ?? 0
  const buildPair = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          annotations(
            { arrows: [{ from: [0, 0], to: rotated.q }], labels: [{ at: rotated.q, text: `q at ${p}` }] },
            { colour: slot(t, 0) },
          ),
          annotations(
            { arrows: [{ from: [0, 0], to: rotated.k }], labels: [{ at: rotated.k, text: `k at ${s}` }] },
            { colour: slot(t, 1) },
          ),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { label: `coordinate ${i}`, limits: [-3, 3] },
          y: { label: `coordinate ${i + ROPE_D / 2}`, limits: [-3, 3] },
        },
      ),
    [rotated, p, s, i, t],
  )
  const buildScore = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines({ x: [{ value: p - s, label: 'p − s' }] }, { dash: 'dashed' }),
          lines([{ name: 'q·k by offset', x: offsets, y: scoreCurve, colour: slot(t, 0), width: 2 }]),
        ],
        { figure: fig, legend: false, x: { label: 'offset p − s', limits: [-80, 80] }, y: { label: 'score q·k' } },
      ),
    [offsets, scoreCurve, p, s, t],
  )
  const buildFreqs = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          referenceLines({ x: [{ value: i, label: `pair ${i}` }] }, { dash: 'dashed' }),
          lines([
            { name: 'plain', x: range(ROPE_D / 2), y: freqs.plain, colour: t.muted, width: 1.5, markers: true },
            {
              name: kind === 'none' ? 'frequencies' : 'rescaled',
              x: range(ROPE_D / 2),
              y: freqs.scaled,
              colour: slot(t, 0),
              width: 2,
              markers: true,
            },
          ]),
        ],
        { figure: fig, x: { label: 'pair i' }, y: { label: 'θ_i (radians per position)', scale: 'log' } },
      ),
    [freqs, kind, i, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="RoPE rotates queries and keys"
      purpose="Rotary embedding turns each coordinate pair of a query or key by its position times a frequency θ_i, so the score q·k depends only on the offset p − s; rescaling the frequencies stretches the positions a model was trained on."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · positions" columns={2}>
            <NumberField
              label="query position p"
              value={p}
              onChange={(x) => set({ p: x })}
              min={0}
              max={64}
              step={1}
              integer
            />
            <NumberField
              label="key position s"
              value={s}
              onChange={(x) => set({ s: x })}
              min={0}
              max={64}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · coordinate pair">
            <NumberField
              label="pair i"
              value={i}
              onChange={(x) => set({ i: x })}
              min={0}
              max={ROPE_D / 2 - 1}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="3 · rescaling" columns={3}>
            <NumberField
              label="base"
              value={base}
              onChange={(x) => set({ base: x })}
              min={100}
              max={100000}
              step={100}
              log
            />
            <Select label="rescaling" value={kind} options={SCALINGS} onChange={(x) => set({ kind: x })} />
            <NumberField
              label="factor s"
              value={factor}
              onChange={(x) => set({ factor: x })}
              min={1}
              max={8}
              step={0.5}
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'q(p) · k(s)', value: fmt(rotated.score) },
        { label: 'q(p + 10) · k(s + 10)', value: fmt(shifted) },
        { label: `θ_${i}`, value: fmt(theta) },
        { label: 'angle of the pair, (p − s)·θ_i', value: `${fmt(((p - s) * theta * 180) / Math.PI)}°` },
      ]}
      caption="omai-engine rotaryAngles and applyRotary on fixed random q and k of width 32 (half layout: pair i is coordinates i and i + 16); position interpolation is rotaryAngles' scale, NTK-aware rescaling raises its base to b s^(d/(d−2)), and YaRN's frequencies are composed here. Left: pair i of q at position p and k at position s; both turn as the positions move, but their angle depends on p − s only, so shifting both by 10 leaves the score unchanged. Middle: the score against the offset. Right: the frequencies, plain (grey) and rescaled; YaRN interpolates only the slow pairs."
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-[1fr_1.3fr_1fr]">
        <ResponsiveChart aspect={1} build={buildPair} />
        <ResponsiveChart aspect={1.3} build={buildScore} />
        <ResponsiveChart aspect={1} build={buildFreqs} />
      </div>
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. Additive biases: ALiBi's slopes and T5's buckets.

const BIAS_T = 24
type BiasKind = 'alibi' | 't5'
const BIAS_KINDS: { value: BiasKind; label: string }[] = [
  { value: 'alibi', label: 'ALiBi' },
  { value: 't5', label: 'T5 buckets' },
]

export function BiasSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({
    kind: 'alibi' as BiasKind,
    heads: 8,
    head: 1,
    buckets: 16,
    maxDistance: 16,
    bidirectional: false as boolean,
  })
  const { kind, heads: nHeads, head, buckets, maxDistance, bidirectional } = v
  const h = Math.min(head, nHeads) - 1
  const slopes = useMemo(() => alibiSlopes(nHeads), [nHeads])
  const grid = useMemo(() => {
    const causal = !bidirectional || kind === 'alibi'
    const b =
      kind === 'alibi'
        ? ((toArray(alibiBias(nHeads, BIAS_T, BIAS_T, true)) as number[][][])[h] ?? [])
        : range(BIAS_T).map((i) => range(BIAS_T).map((j) => t5Bucket(j - i, { buckets, maxDistance, bidirectional })))
    // Rows drawn with the first query at the top (a heatmap's row 0 is at the bottom).
    return range(BIAS_T)
      .map((i) => range(BIAS_T).map((j) => (!causal || j <= i ? (b[i]?.[j] ?? Number.NaN) : Number.NaN)))
      .reverse()
  }, [kind, nHeads, h, buckets, maxDistance, bidirectional])
  const rel = useMemo(() => range(81).map((r) => r - 40), [])
  const curves = useMemo(() => {
    if (kind === 'alibi') return slopes.map((m) => rel.map((r) => (r <= 0 ? m * r : Number.NaN)))
    return [rel.map((r) => t5Bucket(r, { buckets, maxDistance, bidirectional }))]
  }, [kind, slopes, rel, buckets, maxDistance, bidirectional])
  const buildGrid = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(grid, {
            x: range(BIAS_T),
            y: range(BIAS_T),
            smooth: 'cells',
            ramp: 'blues',
            label: kind === 'alibi' ? 'bias' : 'bucket',
          }),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'key position', limits: [-0.5, BIAS_T - 0.5] },
          y: { label: 'query position', limits: [-0.5, BIAS_T - 0.5], format: (y) => String(BIAS_T - 1 - y) },
        },
      ),
    [grid, kind],
  )
  const buildCurves = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            curves.map((c, k) => ({
              name: kind === 'alibi' ? `head ${k + 1}` : 'bucket',
              x: rel,
              y: c,
              colour: kind === 'alibi' ? slot(t, k % 8) : slot(t, 0),
              width: kind === 'alibi' && k !== h ? 1 : 2.5,
            })),
          ),
        ],
        {
          figure: fig,
          legend: kind === 'alibi' && nHeads <= 8,
          x: { label: 'relative position (key − query)', limits: [-40, 40] },
          y: { label: kind === 'alibi' ? 'bias −m_h·distance' : 'bucket' },
        },
      ),
    [curves, rel, kind, h, nHeads, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="ALiBi and T5 position biases"
      purpose="Relative position can enter as a bias added to the scores: ALiBi penalises distance linearly at a fixed geometric slope per head; T5 learns one scalar per bucket of distance, with exact buckets nearby and logarithmic ones far away."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · scheme" columns={3}>
            <Select label="bias" value={kind} options={BIAS_KINDS} onChange={(k) => set({ kind: k })} />
            <NumberField
              label="heads"
              value={nHeads}
              onChange={(x) => set({ heads: x })}
              min={1}
              max={12}
              step={1}
              integer
            />
            <NumberField
              label="head shown"
              value={Math.min(head, nHeads)}
              onChange={(x) => set({ head: x })}
              min={1}
              max={nHeads}
              step={1}
              integer
            />
          </ControlPanel>
          {kind === 't5' && (
            <ControlPanel title="2 · T5 buckets" columns={3}>
              <NumberField
                label="buckets"
                value={buckets}
                onChange={(x) => set({ buckets: x })}
                min={4}
                max={32}
                step={2}
                integer
              />
              <NumberField
                label="max distance"
                value={maxDistance}
                onChange={(x) => set({ maxDistance: x })}
                min={4}
                max={64}
                step={1}
                integer
              />
              <Toggle label="bidirectional" value={bidirectional} onChange={(x) => set({ bidirectional: x })} />
            </ControlPanel>
          )}
        </div>
      }
      readouts={
        kind === 'alibi'
          ? [{ label: `m_${h + 1}`, value: fmt(slopes[h]) }]
          : [
              {
                label: 'bucket at distance 100',
                value: String(t5Bucket(-100, { buckets, maxDistance, bidirectional })),
              },
            ]
      }
      caption="omai-engine alibiBias and alibiSlopes; T5's bucketing (Raffel et al.) is composed here. Left: the bias (ALiBi, for the head shown) or the bucket index (T5) for every query and key in a causal model, or both directions with T5 bidirectional. Right: ALiBi's lines, one per head, steepest for head 1; or T5's bucket against the relative position, flat beyond the max distance."
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
        <ResponsiveChart aspect={1.05} build={buildGrid} />
        <ResponsiveChart aspect={1.05} build={buildCurves} />
      </div>
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 4. Key–value cache memory.

const PRECISIONS = [
  { value: 2, label: '16-bit' },
  { value: 1, label: '8-bit' },
  { value: 4, label: '32-bit' },
]

export function KvCacheSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({
    layers: 32,
    heads: 32,
    headDim: 128,
    kvHeads: 8,
    latent: 512,
    rope: 64,
    context: 8192,
    batch: 1,
    bytes: 2,
  })
  const { layers, heads: h, headDim, latent, rope, context, batch, bytes } = v
  const kvHeads = Math.min(v.kvHeads, h)
  const layouts = useMemo(() => {
    const base = { layers, heads: h, headDim, bytesPerValue: bytes }
    return [
      { name: 'MHA', m: kvCacheSize(base, context, batch) },
      { name: `GQA (g = ${kvHeads})`, m: kvCacheSize({ ...base, kvHeads }, context, batch) },
      { name: 'MQA', m: kvCacheSize({ ...base, kvHeads: 1 }, context, batch) },
      { name: 'MLA', m: kvCacheSize({ ...base, latent: { dim: latent, ropeDim: rope } }, context, batch) },
    ]
  }, [layers, h, headDim, bytes, kvHeads, latent, rope, context, batch])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(
            layouts.map((l) => l.name),
            [{ name: 'cache', values: layouts.map((l) => l.m.bytes / 2 ** 30), colour: slot(t, 0) }],
          ),
        ],
        { figure: fig, legend: false, x: { label: 'attention' }, y: { label: 'cache (GiB)' } },
      ),
    [layouts, t],
  )
  const field = (
    label: string,
    key: 'layers' | 'heads' | 'headDim' | 'kvHeads' | 'latent' | 'rope' | 'context' | 'batch',
    min: number,
    max: number,
    step: number,
  ) => (
    <NumberField
      label={label}
      value={v[key]}
      onChange={(x) => set({ [key]: x })}
      min={min}
      max={max}
      step={step}
      integer
    />
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Key–value cache memory"
      purpose="A decoder caches a key and a value per layer, head and token, 2·layers·g·d_h numbers per token; sharing key–value heads (GQA, MQA) or caching one latent (MLA) shrinks the cache, which bounds the batch and context that fit."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · model" columns={3}>
            {field('layers', 'layers', 1, 96, 1)}
            {field('query heads h', 'heads', 1, 128, 1)}
            {field('head width d_h', 'headDim', 32, 256, 32)}
          </ControlPanel>
          <ControlPanel title="2 · sharing" columns={3}>
            {field('GQA key–value heads g', 'kvHeads', 1, 128, 1)}
            {field('MLA latent d_c', 'latent', 64, 1024, 64)}
            {field('MLA rotary d_R', 'rope', 0, 128, 16)}
          </ControlPanel>
          <ControlPanel title="3 · use" columns={3}>
            {field('context tokens', 'context', 512, 131072, 512)}
            {field('batch', 'batch', 1, 64, 1)}
            <Select label="precision" value={bytes} options={PRECISIONS} onChange={(b) => set({ bytes: b })} />
          </ControlPanel>
        </div>
      }
      readouts={layouts.map((l) => ({
        label: `${l.name} per token`,
        value: `${fmt(l.m.bytesPerToken / 1024)} KiB (${fmt(l.m.relativeToMultiHead * 100)}%)`,
      }))}
      caption="The cache for the batch at the chosen context length, by attention layout: 2 · layers · g · d_h values per token for multi-head (g = h), grouped-query and multi-query attention, and layers · (d_c + d_R) for multi-head latent attention (a calculator composed here; omai-engine leaves such sizes to the page). Percentages are relative to multi-head attention with the same h and d_h."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------
// 5. FlashAttention's tiled online softmax.

const FT = 12
const draw = (name: string, d: number) =>
  toArray(mul(normal(keyFromPath(0, 'flash', name), [FT, d]), 1.2)) as number[][]
const FLASH = { q: draw('q', 4), k: draw('k', 4), v: draw('v', 2) }

export function FlashAttentionSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ queryBlock: 4, keyBlock: 3, causal: true as boolean })
  const { queryBlock, keyBlock, causal } = v
  const exact = useMemo(
    () => toArray(attention(FLASH.q, FLASH.k, FLASH.v, causal ? { causal: true } : {}).output) as number[][],
    [causal],
  )
  const steps = useMemo(
    () => flashAttentionSteps(FLASH.q, FLASH.k, FLASH.v, { queryBlock, keyBlock, causal }),
    [queryBlock, keyBlock, causal],
  )
  const playback = usePlayback(steps.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [steps, pause, seek])
  const at = steps[Math.min(playback.frame, steps.length - 1)] ?? steps[0]
  const order = useMemo(() => {
    const z = range(FT).map(() => range(FT).map(() => Number.NaN))
    at?.tiles.forEach((tile, n) => {
      if (n >= at.t) return
      for (let i = tile.queries[0]; i < tile.queries[1]; i++)
        for (let j = tile.keys[0]; j < tile.keys[1]; j++) if (!causal || j <= i) (z[i] ?? [])[j] = n + 1
    })
    return z.reverse()
  }, [at, causal])
  const box = useMemo(() => {
    if (!at?.tile) return { x: [] as number[], y: [] as number[] }
    const [q0, q1] = at.tile.queries
    const [k0, k1] = at.tile.keys
    const top = FT - 1 - q0 + 0.5
    const bottom = FT - 1 - (q1 - 1) - 0.5
    return { x: [k0 - 0.5, k1 - 0.5, k1 - 0.5, k0 - 0.5, k0 - 0.5], y: [bottom, bottom, top, top, bottom] }
  }, [at])
  const errors = useMemo(
    () =>
      range(FT).map((i) => {
        const l = at?.normaliser[i] ?? 0
        if (!(l > 0)) return Number.NaN
        const a = at?.accumulator[i] ?? []
        return Math.max(...[0, 1].map((c) => Math.abs((a[c] ?? 0) / l - (exact[i]?.[c] ?? 0))))
      }),
    [at, exact],
  )
  const worst = Math.max(...errors.map((e) => (Number.isFinite(e) ? e : 0)))
  const buildTiles = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(order, { x: range(FT), y: range(FT), smooth: 'cells', ramp: 'blues', label: 'tile step' }),
          lines([{ name: 'current tile', x: box.x, y: box.y, colour: slot(t, 1), width: 2.5 }]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          legend: false,
          x: { label: 'key', limits: [-0.5, FT - 0.5] },
          y: { label: 'query', limits: [-0.5, FT - 0.5], format: (y) => String(FT - 1 - y) },
        },
      ),
    [order, box, t],
  )
  const buildErrors = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          bars(range(FT).map(String), [
            {
              name: 'error',
              values: errors.map((e) => (Number.isFinite(e) ? Math.max(e, 1e-17) : 1e-17)),
              colour: slot(t, 0),
            },
          ]),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'query' },
          y: { label: '|a/ℓ − exact output|', scale: 'log', limits: [1e-17, 10] },
        },
      ),
    [errors, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Tiled attention with the online softmax"
      purpose="FlashAttention never stores the whole score matrix: it folds one tile of scores at a time into a running maximum, normaliser and output per query, rescaling what it has when the maximum grows, and ends on exactly softmax(QKᵀ)V."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · tiles" columns={3}>
            <NumberField
              label="queries per tile"
              value={queryBlock}
              onChange={(x) => set({ queryBlock: x })}
              min={1}
              max={6}
              step={1}
              integer
            />
            <NumberField
              label="keys per tile"
              value={keyBlock}
              onChange={(x) => set({ keyBlock: x })}
              min={1}
              max={6}
              step={1}
              integer
            />
            <Toggle label="causal" value={causal} onChange={(x) => set({ causal: x })} />
          </ControlPanel>
          <Player controller={playback} stamp={(k) => `2 · tile ${k} of ${steps.length - 1}`} />
        </div>
      }
      readouts={[
        { label: 'tiles done', value: `${at?.t ?? 0} of ${at?.tiles.length ?? 0}` },
        { label: 'skipped by the causal mask', value: String(at?.skipped ?? 0) },
        { label: 'largest error of a/ℓ so far', value: worst.toExponential(1) },
      ]}
      caption="A tiled pass with the online softmax (composed here; omai-engine leaves the stepper to the page) on random q, k (12 × 4) and v (12 × 2), checked against omai-engine attention. Left: the score matrix coloured by the step at which each cell's tile was folded in (empty: not yet, or hidden); the outline is the current tile. Right: for each query, how far the running output a/ℓ is from the exact attention output (queries with nothing folded in yet sit at the floor); every row reaches rounding error once its last tile is in."
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
        <ResponsiveChart aspect={1.05} build={buildTiles} />
        <ResponsiveChart aspect={1.05} build={buildErrors} />
      </div>
    </FigureFrame>
  )
}
