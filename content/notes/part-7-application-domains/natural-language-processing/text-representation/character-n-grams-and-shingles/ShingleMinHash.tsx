import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Textarea } from '@/components/ui/textarea'
import { jaccard, minhash, shingles } from '../_shared/text'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'

const PRESETS = {
  rose: { label: 'a rose', a: 'a rose is a rose is a rose', b: 'a rose is a flower which is a rose' },
  fox: {
    label: 'one edit',
    a: 'the quick brown fox jumps over the lazy dog',
    b: 'the quick brown fox jumped over the lazy dog',
  },
  news: {
    label: 'reworded news',
    a: 'The central bank raised interest rates by a quarter point on Tuesday, citing persistent inflation in services.',
    b: 'On Tuesday the central bank raised interest rates by a quarter point, citing persistent services inflation.',
  },
} as const
type Preset = keyof typeof PRESETS | 'custom'
type Unit = 'word' | 'char'
const PRESET_OPTIONS: { value: Preset; label: string }[] = [
  ...(Object.keys(PRESETS) as (keyof typeof PRESETS)[]).map((key) => ({ value: key, label: PRESETS[key].label })),
  { value: 'custom', label: 'custom' },
]
const UNITS: { value: Unit; label: string }[] = [
  { value: 'word', label: 'words' },
  { value: 'char', label: 'characters' },
]

const MAX_HASHES = 256

/** Shingle two texts, compare the exact resemblance with its MinHash estimate as hash functions are added. */
export function ShingleMinHash() {
  const tk = useTokens()
  const { values: state, set } = useParams({ preset: 'fox' as Preset, unit: 'word' as Unit, k: 2, K: 64, seed: 5 })

  // Typed texts are kept while an example is shown, and come back with "custom".
  const [custom, setCustom] = useState<{ a: string; b: string }>({ a: PRESETS.fox.a, b: PRESETS.fox.b })
  const { a, b } = state.preset === 'custom' ? custom : PRESETS[state.preset]
  const edit = (next: { a: string; b: string }) => {
    setCustom(next)
    set({ preset: 'custom' })
  }

  // Salts for the hash functions: fixed per seed, so moving the K slider only reveals more of the same functions.
  const salts = useMemo(() => {
    const r = new Generator(keyFromPath(0, state.seed))
    return Array.from({ length: MAX_HASHES }, () => Math.floor(item(r.uniform([])) * 0xffffffff) >>> 0)
  }, [state.seed])

  const m = useMemo(() => {
    const sa = shingles(a, state.unit, state.k)
    const sb = shingles(b, state.unit, state.k)
    let inter = 0
    for (const x of sa) if (sb.has(x)) inter++
    const J = jaccard(sa, sb)
    const ha = minhash(sa, salts)
    const hb = minhash(sb, salts)
    // Running estimate: the fraction of agreeing minima among the first j hash functions.
    const est: number[] = []
    let agree = 0
    for (let j = 0; j < MAX_HASHES; j++) {
      if (sa.size && sb.size && ha[j] === hb[j]) agree++
      est.push(agree / (j + 1))
    }
    return { sa, sb, inter, J, est }
  }, [a, b, state.unit, state.k, salts])

  const build = useCallback(
    (fig: Figure) => {
      const xs = Array.from({ length: state.K }, (_, i) => i + 1)
      const sd = xs.map((j) => Math.sqrt((m.J * (1 - m.J)) / j))
      return cartesian(
        [
          lines([
            { name: 'MinHash estimate', x: xs, y: m.est.slice(0, state.K), colour: tk.tab0, width: 2 },
            {
              name: 'true resemblance $J$',
              x: [1, state.K],
              y: [m.J, m.J],
              colour: tk.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
            {
              name: '$J \\pm 2$ standard deviations',
              x: xs,
              y: sd.map((s) => Math.min(1, m.J + 2 * s)),
              colour: tk.tab1,
              width: 2,
              dash: 'dashed',
            },
            {
              name: '$J - 2$ sd',
              x: xs,
              y: sd.map((s) => Math.max(0, m.J - 2 * s)),
              colour: tk.tab1,
              width: 2,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'number of hash functions', limits: [1, Math.max(2, state.K)] },
          y: { label: 'resemblance', limits: [0, 1] },
        },
      )
    },
    [m, state.K, tk],
  )

  const estimate = m.est[state.K - 1]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Shingles and MinHash"
      caption="Edit the two texts or pick an example. Each text becomes its set of $k$-shingles (runs of $k$ words or $k$ characters). The resemblance $J$ is the Jaccard similarity of the two sets. MinHash keeps, for each hash function, the smallest hash in each set; the fraction of functions whose minima agree estimates $J$. With $K$ hash functions the estimate has standard deviation $\sqrt{J(1 - J)/K}$; it wanders early and settles inside the dashed band of $\pm 2$ standard deviations as functions are added."
      controls={
        <>
          <Select label="example" value={state.preset} options={PRESET_OPTIONS} onChange={(v) => set({ preset: v })} />
          <Choice label="shingle unit" value={state.unit} options={UNITS} onChange={(v) => set({ unit: v })} />
          <NumberField
            label="shingle size $k$"
            value={state.k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={10}
            step={1}
            integer
          />
          <NumberField
            label="hash functions $K$"
            value={state.K}
            onChange={(v) => set({ K: v })}
            min={1}
            max={MAX_HASHES}
            step={1}
            integer
            format={(v) => v.toFixed(0)}
          />
          <NumberField label="seed" value={state.seed} onChange={(v) => set({ seed: v })} min={0} step={1} integer />
        </>
      }
      readouts={[
        { label: '|S(A)|', value: m.sa.size },
        { label: '|S(B)|', value: m.sb.size },
        { label: 'shared', value: m.inter },
        { label: 'resemblance J', value: formatNumber(m.J) },
        { label: 'containment of A in B', value: formatNumber(m.sa.size ? m.inter / m.sa.size : 0) },
        { label: `MinHash estimate, K = ${state.K}`, value: formatNumber(estimate) },
        { label: 'standard deviation', value: formatNumber(Math.sqrt((m.J * (1 - m.J)) / state.K)) },
      ]}
    >
      <div className="flex flex-col gap-3">
        <div className="grid gap-3 sm:grid-cols-2">
          <label className="space-y-1 text-xs text-muted-foreground">
            text A
            <Textarea
              value={a}
              onChange={(e) => {
                edit({ a: e.target.value, b })
              }}
              className="min-h-10 font-mono text-sm text-foreground"
            />
          </label>
          <label className="space-y-1 text-xs text-muted-foreground">
            text B
            <Textarea
              value={b}
              onChange={(e) => {
                edit({ a, b: e.target.value })
              }}
              className="min-h-10 font-mono text-sm text-foreground"
            />
          </label>
        </div>
        <ResponsiveChart aspect={720 / 260} narrowAspect={1.4} build={build} />
      </div>
    </FigureFrame>
  )
}
