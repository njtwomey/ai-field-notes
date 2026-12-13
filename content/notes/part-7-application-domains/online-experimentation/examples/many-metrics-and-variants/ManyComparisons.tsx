import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Choice,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { fitRange } from 'omai-render/figure'
import { zeroRange } from '../../_shared/figure-helpers'
import { Generator, keyFromPath } from 'omai-engine/random'
import { ndtr } from 'omai-engine/numerics/special'
import { item, linspace, toFlat } from 'omai-engine/tensor'

type Correction = 'none' | 'bonferroni' | 'holm' | 'bh'
type Alpha = '0.01' | '0.05' | '0.1'

const EXPERIMENTS = 2000
const MAX_COMPARISONS = 100
const ALPHAS: { value: Alpha; label: string }[] = [
  { value: '0.01', label: '0.01' },
  { value: '0.05', label: '0.05' },
  { value: '0.1', label: '0.10' },
]
const CORRECTIONS: { value: Correction; label: string }[] = [
  { value: 'none', label: 'none' },
  { value: 'bonferroni', label: 'Bonferroni' },
  { value: 'holm', label: 'Holm' },
  { value: 'bh', label: 'Benjamini–Hochberg' },
]

/** Which of the p-values a procedure rejects at level α. */
function reject(p: number[], alpha: number, method: Correction): boolean[] {
  const n = p.length
  if (method === 'none') return p.map((q) => q < alpha)
  if (method === 'bonferroni') return p.map((q) => q < alpha / n)
  const order = p.map((q, i) => [q, i] as const).sort((a, b) => a[0] - b[0])
  const out = new Array<boolean>(n).fill(false)
  if (method === 'holm') {
    // Step down: reject the i-th smallest while it is below α/(n − i + 1); stop at the first that is not.
    for (let i = 0; i < n && order[i][0] < alpha / (n - i); i++) out[order[i][1]] = true
    return out
  }
  // Benjamini–Hochberg: reject every p-value up to the largest rank i with p₍ᵢ₎ ≤ iα/n.
  let last = -1
  order.forEach(([q], i) => {
    if (q <= ((i + 1) * alpha) / n) last = i
  })
  for (let i = 0; i <= last; i++) out[order[i][1]] = true
  return out
}

/**
 * Null A/B/n experiments: k variants, each compared with one shared control on m metrics, with no real effects. The
 * chance that at least one comparison looks significant grows quickly with the number of comparisons.
 */
export function ManyComparisons() {
  const t = useTokens()
  const { values, set } = useParams({
    metrics: 10,
    variants: 3,
    alpha: '0.05' as Alpha,
    method: 'none' as Correction,
    shown: 1,
    seed: 1,
  })
  const { metrics: m, variants: k, method, shown, seed } = values
  const a = Number(values.alpha)
  const n = m * k

  const sim = useMemo(() => {
    const g = new Generator(keyFromPath(0, seed))
    // z for variant v on metric j is (X_vj − C_j)/√2: variants share the control's noise C_j, as in a real A/B/n test.
    return Array.from({ length: EXPERIMENTS }, () => {
      const control = Array.from({ length: m }, () => item(g.normal([])))
      return Array.from({ length: k }, () => control.map((c) => (item(g.normal([])) - c) / Math.SQRT2)).flat()
    })
  }, [m, k, seed])

  const r = useMemo(() => {
    const pValues = sim.map((zs) => zs.map((z) => 2 * (1 - item(ndtr(Math.abs(z))))))
    const anyRaw = pValues.filter((p) => p.some((q) => q < a)).length / EXPERIMENTS
    const anyCorrected = pValues.filter((p) => reject(p, a, method).some(Boolean)).length / EXPERIMENTS
    const example = pValues[shown - 1]
    return { anyRaw, anyCorrected, example, flags: reject(example, a, method) }
  }, [sim, a, method, shown])

  const detail = useMemo(() => {
    // Comparisons are laid out by metric, with the variants side by side within each metric.
    const position = (i: number) => {
      const variant = Math.floor(i / m)
      const metric = i % m
      return metric + 1 + (variant - (k - 1) / 2) * (0.6 / Math.max(k, 1))
    }
    const logp = r.example.map((p) => -Math.log10(p))
    const idx = r.example.map((_, i) => i)
    const hits = idx.filter((i) => r.flags[i])
    const misses = idx.filter((i) => !r.flags[i])
    return {
      logp,
      misses: { x: misses.map(position), y: misses.map((i) => logp[i]) },
      hits: { x: hits.map(position), y: hits.map((i) => logp[i]) },
    }
  }, [r.example, r.flags, m, k])

  const detailX = useHeldRange(fitRange([0.5, m + 0.5], [0, 1], 0.04))
  const detailY = useHeldRange(zeroRange([...detail.logp, -Math.log10(a / n)]))
  const buildDetail = useCallback(
    (fig: Figure) => {
      const sets: PointSet[] = []
      if (detail.misses.x.length > 0) sets.push({ name: 'not significant', ...detail.misses, colour: t.muted, size: 8 })
      if (detail.hits.x.length > 0) sets.push({ name: 'false positive', ...detail.hits, colour: t.tab1, size: 8 })
      return cartesian(
        [
          ...(sets.length > 0 ? [points(sets)] : []),
          lines([
            {
              name: '$\\alpha$, uncorrected',
              x: [0.5, m + 0.5],
              y: [-Math.log10(a), -Math.log10(a)],
              colour: t.tab0,
              dash: 'dashed',
              width: 2,
            },
            {
              name: '$\\alpha / (mk)$, Bonferroni',
              x: [0.5, m + 0.5],
              y: [-Math.log10(a / n), -Math.log10(a / n)],
              colour: t.tab2,
              dash: 'dashed',
              width: 2,
            },
          ]),
        ],
        { figure: fig, x: { label: 'metric', limits: detailX }, y: { label: '$-\\log_{10} p$', limits: detailY } },
      )
    },
    [detail, m, a, n, detailX, detailY, t],
  )

  const counts = useMemo(() => toFlat(linspace(1, MAX_COMPARISONS, MAX_COMPARISONS)), [])
  const curveX = useHeldRange(fitRange([1, MAX_COMPARISONS, n], [0, 1], 0.04))
  const buildCurve = useCallback(
    (fig: Figure) => {
      const sets: PointSet[] = [{ name: 'simulated, uncorrected', x: [n], y: [r.anyRaw], colour: t.tab1, size: 9 }]
      if (method !== 'none')
        sets.push({
          name: 'simulated, corrected',
          x: [n],
          y: [r.anyCorrected],
          colour: t.fg,
          symbol: 'diamond',
          size: 10,
        })
      return cartesian(
        [
          lines([
            {
              name: '$1 - (1 - \\alpha)^n$, independent tests',
              x: counts,
              y: counts.map((c) => 1 - (1 - a) ** c),
              colour: t.tab0,
              width: 2,
            },
            { name: '$\\alpha$', x: [1, MAX_COMPARISONS], y: [a, a], colour: t.tab2, dash: 'dashed', width: 2 },
          ]),
          points(sets),
        ],
        {
          figure: fig,
          x: { label: 'comparisons $mk$', limits: curveX },
          y: { label: '$P$(at least one false positive)', limits: [0, 1] },
        },
      )
    },
    [counts, a, n, r.anyRaw, r.anyCorrected, method, curveX, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Search enough comparisons and one will win"
      caption="Every comparison here is null: no variant changes any metric. The left chart shows one experiment's p-values on a $-\log_{10}$ scale, one column per metric with the variants side by side; points above the line are declared significant. The right chart shows how often an experiment produces at least one false positive, against the number of comparisons $mk$. Variants share a control, so their comparisons are correlated and the rate sits a little below the independence curve. Choose a correction to bring the rate back to $\alpha$."
      controls={
        <>
          <NumberField
            label="metrics $m$"
            value={m}
            onChange={(v) => set({ metrics: v })}
            min={1}
            max={20}
            step={1}
            integer
          />
          <NumberField
            label="variants $k$"
            value={k}
            onChange={(v) => set({ variants: v })}
            min={1}
            max={5}
            step={1}
            integer
          />
          <Choice label="$\alpha$" value={values.alpha} options={ALPHAS} onChange={(v) => set({ alpha: v })} />
          <Select label="correction" value={method} options={CORRECTIONS} onChange={(v) => set({ method: v })} />
          <NumberField
            label="experiment shown"
            value={shown}
            onChange={(v) => set({ shown: v })}
            min={1}
            max={40}
            step={1}
            integer
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={20} step={1} integer />
        </>
      }
      readouts={[
        { label: 'comparisons $mk$', value: String(n) },
        { label: '$1 - (1 - \\alpha)^{mk}$', value: formatNumber(1 - (1 - a) ** n) },
        { label: '$P(\\geq 1$ false positive), uncorrected', value: formatNumber(r.anyRaw) },
        {
          label: `$P(\\geq 1$ false positive), ${method === 'none' ? 'no correction' : (CORRECTIONS.find((c) => c.value === method)?.label ?? method)}`,
          value: formatNumber(r.anyCorrected),
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={360 / 320} build={buildDetail} />
        <ResponsiveChart aspect={360 / 320} build={buildCurve} />
      </div>
    </FigureFrame>
  )
}
