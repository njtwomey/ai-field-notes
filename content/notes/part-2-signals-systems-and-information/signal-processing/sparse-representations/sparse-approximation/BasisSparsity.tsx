import { useCallback, useMemo } from 'react'
import { dct, idct } from 'omai-engine/numerics/fourier'
import { wavedec, waverec } from 'omai-engine/signal'
import { abs, toFlat, topk } from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { rowBaselines } from '../_shared/rows'

const N = 64
const LEVELS = 6
const T = Array.from({ length: N }, (_, i) => i)

const smooth = (i: number) => 1.5 * Math.exp(-(((i - 22) / 7) ** 2)) - 0.9 * Math.exp(-(((i - 46) / 9) ** 2)) + 0.2
const steps = (i: number) => (i < 16 ? 0.8 : i < 40 ? -0.6 : i < 48 ? 1.4 : 0.2)
const SPIKES: Record<number, number> = { 9: 1.6, 23: -1.1, 37: 0.9, 54: -1.4 }

const SIGNALS = {
  smooth: { label: 'smooth (two bumps)', at: smooth },
  steps: { label: 'piecewise constant', at: steps },
  spikes: { label: 'four spikes', at: (i: number) => SPIKES[i] ?? 0 },
  mixed: { label: 'smooth plus spikes', at: (i: number) => smooth(i) + (SPIKES[i] ?? 0) },
} as const
type SignalId = keyof typeof SIGNALS

const BASES = [
  { id: 'spikes', label: 'spikes', slot: 0 },
  { id: 'cosines', label: 'cosines (DCT)', slot: 1 },
  { id: 'haar', label: 'Haar wavelets', slot: 2 },
] as const
type BasisId = (typeof BASES)[number]['id']

/** The coefficients of x in an orthonormal basis, and the synthesis that maps coefficients back to samples. */
function analyse(
  x: number[],
  basis: BasisId,
): { c: number[]; synth: (c: number[]) => number[]; name: (j: number) => string } {
  if (basis === 'spikes') return { c: x, synth: (c) => c, name: (j) => `spike at $i = ${j}$` }
  if (basis === 'cosines')
    return {
      c: toFlat(dct(x, 2, { norm: 'ortho' })),
      synth: (c) => toFlat(idct(c, 2, { norm: 'ortho' })),
      name: (j) => `cosine $k = ${j}$`,
    }
  // omai lists [approximation, coarsest detail, …, finest detail]; the coefficients here run approximation, then the
  // details from the finest to the coarsest.
  const [approx, ...coarseFirst] = wavedec(x, 'haar', { level: LEVELS }).map((part) => toFlat(part))
  const parts = [approx, ...coarseFirst.reverse()]
  const synth = (c: number[]) => {
    let at = 0
    const cut = parts.map((p) => {
      const out = c.slice(at, at + p.length)
      at += p.length
      return out
    })
    return toFlat(waverec([cut[0], ...cut.slice(1).reverse()], 'haar'))
  }
  // Coefficient 0 is the constant; then the details from the finest (width 2) to the coarsest (width 64).
  const name = (j: number) => {
    if (j === 0) return 'constant'
    let at = 1
    for (let level = 1; level < parts.length; level++) {
      const len = parts[level].length
      if (j < at + len) return `Haar, width ${2 ** level}, at $i = ${(j - at) * 2 ** level}$`
      at += len
    }
    return `Haar ${j}`
  }
  return { c: parts.flat(), synth, name }
}

/** Hard thresholding: keep the s entries of largest magnitude (the earlier index first among equals), zero the rest. */
function hardThreshold(c: number[], s: number): number[] {
  const kept = new Set(toFlat(topk(abs(c), Math.min(s, c.length)).indices))
  return c.map((v, j) => (kept.has(j) ? v : 0))
}

/** The atoms an approximation uses, largest coefficient first, at most this many drawn. */
const MAX_ATOMS = 8

/** The relative error of the best s-term approximation for s = 0..N: by Parseval, the energy of the dropped tail. */
function errorCurve(c: number[]): number[] {
  const e = c.map((v) => v * v).sort((a, b) => b - a)
  const total = e.reduce((a, b) => a + b, 0)
  const out: number[] = []
  let tail = total
  for (let s = 0; s <= N; s++) {
    out.push(Math.sqrt(Math.max(tail, 0) / total))
    if (s < N) tail -= e[s]
  }
  return out
}

export function BasisSparsity() {
  const tk = useTokens()
  const { values, set } = useParams({ signal: 'smooth' as SignalId, basis: 'cosines' as BasisId, s: 10 })
  const { signal, basis, s } = values
  const slots = useMemo(() => [tk.tab0, tk.tab1, tk.tab2], [tk])
  const x = useMemo(() => T.map(SIGNALS[signal].at), [signal])
  const all = useMemo(() => BASES.map((b) => ({ ...b, ...analyse(x, b.id) })), [x])
  const curves = useMemo(() => all.map((b) => errorCurve(b.c)), [all])
  const shown = all.find((b) => b.id === basis) ?? all[0]
  const approx = useMemo(() => shown.synth(hardThreshold(shown.c, s)), [shown, s])
  const atoms = useMemo(() => {
    const order = shown.c
      .map((_, j) => j)
      .sort((a, b) => Math.abs(shown.c[b]) - Math.abs(shown.c[a]))
      .slice(0, Math.min(s, MAX_ATOMS))
    const curves = order.map((j) => {
      const unit = new Array<number>(N).fill(0)
      unit[j] = shown.c[j]
      return { j, c: shown.c[j], y: shown.synth(unit) }
    })
    // Each atom times its coefficient is scaled to fill its own row, so small coefficients still show their shape.
    return curves.map((a, r) => ({
      ...a,
      y: a.y.map((v) => (0.4 * v) / Math.max(...a.y.map(Math.abs), 1e-12)),
      offset: -r,
      label: `${shown.name(a.j)}, coefficient ${formatNumber(a.c)}`,
    }))
  }, [shown, s])
  const sAxis = useMemo(() => Array.from({ length: N + 1 }, (_, s) => s), [])
  const floored = useMemo(() => curves.map((c) => c.map((v) => Math.max(v, 1e-4))), [curves])

  const buildSignal = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'signal', x: T, y: x, colour: tk.muted, width: 3 },
            { name: `${s}-term approximation`, x: T, y: approx, colour: slots[shown.slot], width: 1.5 },
          ]),
          points([{ name: 'samples', x: T, y: x, colour: tk.muted, size: 3 }]),
        ],
        { figure: fig, x: { label: 'sample $i$', limits: [0, N - 1] }, y: { label: 'value' } },
      ),
    [x, approx, s, shown, slots, tk],
  )
  const buildError = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            BASES.map((b, i) => ({
              name: b.label,
              x: sAxis,
              y: floored[i],
              colour: slots[b.slot],
              width: b.id === basis ? 2.5 : 1.25,
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'terms kept $s$', limits: [0, N] },
          y: { label: 'relative error', scale: 'log', limits: [1e-4, 1] },
        },
      ),
    [sAxis, floored, basis, slots],
  )
  const buildAtoms = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...rowBaselines(
            atoms.map((a) => a.offset),
            atoms.map((a) => a.label),
            [0, N - 1],
            tk.muted,
          ),
          lines(
            atoms.map((a) => ({
              name: a.label,
              x: T,
              y: a.y.map((v) => v + a.offset),
              colour: slots[shown.slot],
              width: 1.5,
            })),
          ),
        ],
        {
          figure: fig,
          legend: false,
          x: { label: 'sample $i$', limits: [0, N - 1] },
          y: { label: 'atoms used, largest coefficient first', limits: [-(atoms.length - 1) - 0.6, 0.9] },
        },
      ),
    [atoms, shown, slots, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The same signal is sparse in one basis and dense in another"
      caption="Left: a signal of 64 samples (grey) and its best approximation with $s$ terms of the chosen basis, the $s$ coefficients of largest magnitude. Right: the relative error of the best $s$-term approximation in each orthonormal basis, the root of the energy left in the dropped coefficients. Drag the vertical line to change $s$. Below: the atoms of the chosen basis that the approximation uses, each multiplied by its coefficient and scaled to fit its row, largest coefficient first (at most eight); the approximation on the left is the sum of all $s$ kept atoms. The smooth signal needs few cosines, the steps few Haar wavelets, the spikes few spikes. No basis serves the smooth signal with spikes added: its error falls slowly in all three."
      controls={
        <>
          <Select
            label="signal"
            value={signal}
            onChange={(v) => set({ signal: v })}
            options={(Object.keys(SIGNALS) as SignalId[]).map((id) => ({ value: id, label: SIGNALS[id].label }))}
          />
          <Select
            width="auto"
            label="approximate in"
            value={basis}
            onChange={(v) => set({ basis: v })}
            options={BASES.map((b) => ({ value: b.id, label: b.label }))}
          />
          <NumberField
            label="terms kept $s$"
            value={s}
            onChange={(v) => set({ s: v })}
            min={1}
            max={N}
            step={1}
            integer
          />
        </>
      }
      readouts={BASES.map((b, i) => ({ label: `error with ${s} ${b.label}`, value: formatNumber(curves[i][s]) }))}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={1.4} build={buildSignal} />
        <ResponsiveChart
          aspect={1.4}
          build={buildError}
          overlay={
            <DraggableLine
              colour={tk.tab3}
              axis="x"
              value={s}
              onChange={(v) => set({ s: v })}
              min={1}
              max={N}
              step={1}
              label="terms kept"
            />
          }
        />
      </div>
      <ResponsiveChart
        aspect={720 / (60 + 44 * atoms.length)}
        narrowAspect={400 / (60 + 44 * atoms.length)}
        build={buildAtoms}
      />
    </FigureFrame>
  )
}
