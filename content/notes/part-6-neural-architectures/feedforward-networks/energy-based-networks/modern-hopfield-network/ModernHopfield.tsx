import { useCallback, useMemo } from 'react'
import { cartesian, columns } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
import { GLYPH_SIZE, LETTERS, glyph } from '../_shared/glyphs'
import { PixelImage } from '../_shared/PixelImage'
import { corrupt, overlap } from '../_shared/spins'
import { attentionWeights, denseRecall, softmaxUpdate, type Separation } from './dense'

const N = GLYPH_SIZE * GLYPH_SIZE
const SUPERSCRIPT = ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸']

/** What a recalled state is: a stored letter exactly, or the nearest one and its overlap. */
function verdict(state: ArrayLike<number>, letters: string[], patterns: Int8Array[]): { ok: boolean; text: string } {
  const signs = Int8Array.from(state, (v) => (v >= 0 ? 1 : -1))
  const m = patterns.map((p) => overlap(p, signs))
  const best = m.reduce((b, v, k) => (v > m[b] ? k : b), 0)
  return m[best] === 1
    ? { ok: true, text: letters[best] }
    : { ok: false, text: `not stored (nearest ${letters[best]}, m = ${formatNumber(m[best])})` }
}

/** Seeded uniform draws. */
function draws(seed: number) {
  const g = new Generator(keyFromPath(0, seed))
  return () => item(g.uniform([]))
}

function Panel({ title, values, note }: { title: string; values: ArrayLike<number>; note: string }) {
  return (
    <div className="flex min-w-0 flex-col gap-1">
      <span className="text-xs text-muted-foreground">{title}</span>
      <PixelImage
        width={GLYPH_SIZE}
        height={GLYPH_SIZE}
        values={values}
        ariaLabel={title}
        className="mx-auto w-full max-w-[160px]"
      />
      <span className="text-xs">{note}</span>
    </div>
  )
}

/**
 * The same corrupted letter recalled by four memories that store the first K letters: the classical Hopfield network,
 * a dense associative memory with F(x) = xⁿ, the exponential memory, and one softmax update of the continuous modern
 * Hopfield network, whose weights over the stored letters are shown as attention weights.
 */
export function ModernHopfield() {
  const tk = useTokens()
  const { values: p, set } = useParams({
    K: 10,
    cueIndex: 3,
    noise: 0.15,
    n: 4,
    beta: 0.1,
    hideHalf: false as boolean,
    seed: 1,
  })
  const { K, cueIndex, noise, n, beta, hideHalf, seed } = p

  const letters = useMemo(() => LETTERS.slice(0, K), [K])
  const patterns = useMemo(() => LETTERS.slice(0, K).map(glyph), [K])
  const cueAt = Math.min(cueIndex, K - 1)

  const cue = useMemo(() => {
    const s = corrupt(glyph(LETTERS[cueAt]), noise, draws(seed))
    if (hideHalf) for (let i = N / 2; i < N; i++) s[i] = -1
    return s
  }, [cueAt, noise, hideHalf, seed])

  const classical = useMemo(
    () => denseRecall(patterns, cue, { kind: 'power', n: 2 }, draws(seed + 1)),
    [patterns, cue, seed],
  )
  const dense = useMemo(() => {
    const f: Separation = { kind: 'power', n }
    return denseRecall(patterns, cue, f, draws(seed + 1))
  }, [patterns, cue, n, seed])
  const exponential = useMemo(() => denseRecall(patterns, cue, { kind: 'exp' }, draws(seed + 1)), [patterns, cue, seed])
  const attended = useMemo(() => softmaxUpdate(patterns, cue, beta), [patterns, cue, beta])
  const weights = useMemo(() => attentionWeights(patterns, cue, beta), [patterns, cue, beta])

  const positions = useMemo(() => letters.map((_, k) => k), [letters])
  const ranked = weights
    .map((w, k) => [w, k] as const)
    .sort((a, b) => b[0] - a[0])
    .slice(0, 3)

  const describe = (s: ArrayLike<number>) => {
    const v = verdict(s, letters, patterns)
    return v.ok ? `recalls ${v.text}` : v.text
  }

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          columns([
            { x: positions, height: weights, width: 0.8, name: 'attention weight', colour: tk.tab0, opacity: 1 },
          ]),
        ],
        {
          figure: fig,
          legend: false,
          x: {
            label: 'stored letter',
            limits: [-0.5, letters.length - 0.5],
            ticks: { interval: 1 },
            format: (v) => (Number.isInteger(v) ? (letters[v] ?? '') : ''),
          },
          y: { label: 'softmax weight', limits: [0, 1] },
        },
      ),
    [positions, weights, letters, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Classical and modern Hopfield networks recall a letter"
      caption={
        <>
          The first K capital letters are stored as 10 × 10 patterns of ±1 (red +1, blue −1). The cue is one of them
          with a fraction of its pixels flipped, or with its lower half blanked. Each memory runs from the cue: the
          classical network is F(x) = x², the dense memory F(x) = xⁿ, the exponential memory F(x) = eˣ, each updated one
          neuron at a time until nothing changes; the softmax update makes one step ξ ← X softmax(β Xᵀ ξ). Letters
          overlap heavily, so the classical network fails with only a few stored, while the exponential memory recalls
          all 26. The bars are the softmax weights on the stored letters, in alphabetical order: at small β they spread
          over many letters and the update returns their average; at large β one letter takes all the weight.
        </>
      }
      controls={
        <>
          <NumberField
            label="stored letters $K$"
            value={K}
            onChange={(v) => set({ K: v })}
            min={1}
            max={LETTERS.length}
            step={1}
            integer
            format={(v) => (v === 1 ? 'A' : `${v} (A–${LETTERS[v - 1]})`)}
          />
          <NumberField
            label="cue letter (within the stored ones)"
            value={cueIndex}
            onChange={(v) => set({ cueIndex: v })}
            min={0}
            max={LETTERS.length - 1}
            step={1}
            integer
            format={(v) => LETTERS[v] ?? ''}
          />
          <NumberField
            label="fraction of pixels flipped"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.4}
            step={0.01}
          />
          <NumberField
            label="dense exponent $n$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={2}
            max={8}
            step={1}
            integer
          />
          <NumberField
            label="inverse temperature $\beta$"
            value={beta}
            onChange={(v) => set({ beta: v })}
            min={0}
            max={0.3}
            step={0.005}
          />
          <Toggle label="blank the lower half" value={hideHalf} onChange={(v) => set({ hideHalf: v })} />
          <NumberField
            label="noise seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            step={1}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'largest weights', value: ranked.map(([w, k]) => `${letters[k]} ${formatNumber(w)}`).join(', ') },
        { label: 'β × N', value: formatNumber(beta * N) },
      ]}
    >
      <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-5">
        <Panel title="cue" values={cue} note={`${LETTERS[cueAt]}, corrupted`} />
        <Panel title="classical, F(x) = x²" values={classical} note={describe(classical)} />
        <Panel title={`dense, F(x) = x${SUPERSCRIPT[n]}`} values={dense} note={describe(dense)} />
        <Panel title="exponential, F(x) = eˣ" values={exponential} note={describe(exponential)} />
        <Panel title="softmax, one step" values={attended} note={describe(attended)} />
      </div>
      <div role="img" aria-label="Softmax weights of the cue on each stored letter" className="mt-3">
        <ResponsiveChart className="min-w-0" aspect={3.6} narrowAspect={2} build={build} />
      </div>
    </FigureFrame>
  )
}
