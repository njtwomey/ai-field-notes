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
import { formatNumber } from 'omai-render/theme'
import { TABLES, type Alpha } from './tables'
import { ndtr, ndtri } from 'omai-engine/numerics/special'
import { item } from 'omai-engine/tensor'
import { slotColour, zeroRange } from '../../_shared/figure-helpers'

const Z_MAX = 6
const ALPHAS: { value: Alpha; label: string }[] = [
  { value: '0.01', label: '0.01' },
  { value: '0.05', label: '0.05' },
  { value: '0.1', label: '0.10' },
]

/** Two-sided Lan–DeMets O'Brien–Fleming-type spending: 2 − 2Φ(z_{1−α/4}/√t) per tail. */
const obfSpent = (t: number, a: number) => 2 * (2 - 2 * item(ndtr(item(ndtri(1 - a / 4)) / Math.sqrt(t))))
/** Lan–DeMets Pocock-type spending: α·log(1 + (e − 1)t). */
const pocockSpent = (t: number, a: number) => a * Math.log(1 + (Math.E - 1) * t)

/**
 * mSPRT boundary on the z-scale at look k of K with batch variance 1: V = 1/k is the variance of the running mean
 * difference and τ = (z_{1−α/2} + z_{0.8})/√K is the effect the fixed-horizon test of all K batches detects with 80%
 * power. Rejects when Z² ≥ (V + τ²)/τ² · (2 log(1/α) + log((V + τ²)/V)).
 */
function msprtBoundary(k: number, K: number, a: number): number {
  const tau2 = (item(ndtri(1 - a / 2)) + item(ndtri(0.8))) ** 2 / K
  const v = 1 / k
  return Math.sqrt(((v + tau2) / tau2) * (2 * Math.log(1 / a) + Math.log((v + tau2) / v)))
}

const clip = (c: number) => (c > Z_MAX ? NaN : c)

const RULES = [
  { key: 'naive', name: 'fixed threshold every look', slot: 0 },
  { key: 'pocock', name: 'Pocock-type', slot: 1 },
  { key: 'obf', name: "O'Brien–Fleming-type", slot: 2 },
  { key: 'msprt', name: 'mSPRT', slot: 3 },
] as const

/**
 * Four ways to analyse an A/A test at K equally spaced looks: the fixed-sample threshold at every look, Lan–DeMets
 * Pocock-type and O'Brien–Fleming-type alpha spending, and the mixture sequential probability ratio test.
 */
export function SequentialComparison() {
  const t = useTokens()
  const { values, set } = useParams({ looks: 10, alpha: '0.05' as Alpha })
  const { looks: K, alpha } = values

  const r = useMemo(() => {
    const a = Number(alpha)
    const table = TABLES[alpha]
    const ks = Array.from({ length: K }, (_, i) => i + 1)
    const z = item(ndtri(1 - a / 2))
    const bounds = {
      naive: ks.map(() => z),
      pocock: table.pocock[K - 1].map(clip),
      obf: table.obf[K - 1].map(clip),
      msprt: ks.map((k) => msprtBoundary(k, K, a)).map(clip),
    }
    const spent = {
      naive: table.naive.slice(0, K),
      pocock: ks.map((k) => pocockSpent(k / K, a)),
      obf: ks.map((k) => obfSpent(k / K, a)),
      msprt: table.msprt[K - 1],
    }
    return {
      a,
      ks,
      bounds,
      spent,
      final: { naive: spent.naive[K - 1], msprt: spent.msprt[K - 1] },
      xEnd: Math.max(K, 2),
    }
  }, [K, alpha])

  const buildBounds = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            RULES.map((rule) => ({
              name: rule.name,
              x: r.ks,
              y: r.bounds[rule.key],
              colour: slotColour(t, rule.slot),
              width: 2,
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'look', limits: [1, r.xEnd] },
          y: { label: 'boundary for $|Z|$', limits: [0, Z_MAX] },
        },
      ),
    [r, t],
  )

  const rateY = useHeldRange(zeroRange([...RULES.flatMap((rule) => r.spent[rule.key]), r.a]))
  const buildRate = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...RULES.map((rule) => ({
              name: rule.name,
              x: r.ks,
              y: r.spent[rule.key],
              colour: slotColour(t, rule.slot),
              width: 2,
            })),
            { name: '$\\alpha$', x: [1, r.xEnd], y: [r.a, r.a], colour: t.fg, dash: 'dashed' as const, width: 2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'look', limits: [1, r.xEnd] },
          y: { label: '$P$(false positive by this look)', limits: rateY },
        },
      ),
    [r, rateY, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Four stopping rules on an A/A test"
      caption="An A/A test analysed at $K$ equally spaced looks and stopped at the first look where $|Z|$ reaches the boundary. Left: each rule's boundary; O'Brien–Fleming-type boundaries above the plotted range are not drawn. Right: the probability, with no true effect, of having stopped by each look. The fixed-sample threshold $z_{1-\alpha/2}$ exceeds $\alpha$ from the second look on. The two alpha-spending designs spend exactly $\alpha$ by the last look, Pocock-type evenly and O'Brien–Fleming-type mostly at the end. The mSPRT, with its mixing scale set to the effect the full fixed-horizon test detects with 80% power, stays far below $\alpha$ because its guarantee covers checking after every observation."
      controls={
        <>
          <NumberField
            label="looks $K$"
            value={K}
            onChange={(v) => set({ looks: v })}
            min={1}
            max={50}
            step={1}
            integer
          />
          <Choice label="$\alpha$" value={alpha} options={ALPHAS} onChange={(v) => set({ alpha: v })} />
        </>
      }
      readouts={[
        { label: 'fixed threshold: false-positive rate', value: formatNumber(r.final.naive) },
        { label: 'alpha spending: false-positive rate', value: formatNumber(Number(alpha)) },
        { label: 'mSPRT: false-positive rate', value: formatNumber(r.final.msprt) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart aspect={360 / 320} build={buildBounds} />
        <ResponsiveChart aspect={360 / 320} build={buildRate} />
      </div>
    </FigureFrame>
  )
}
