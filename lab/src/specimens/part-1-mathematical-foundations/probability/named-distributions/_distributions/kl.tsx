/**
 * Kullback–Leibler divergence with omai-engine/dists: closed forms (klDivergence), Monte Carlo (klMonteCarlo) and
 * adaptive quadrature (numerics/quadrature) of the integrand p log(p/q); the forward and reverse fits of a normal to a
 * bimodal mixture by L-BFGS (optim) with autodiff gradients through Gauss–Hermite expectations (normalExpectation).
 */
import * as D from 'omai-engine/dists'
import { normalExpectation, quad, trapezoid } from 'omai-engine/numerics/quadrature'
import { lbfgs, lbfgsAlgorithm } from 'omai-engine/optim'
import { foldIn, keyFromPath, type Key } from 'omai-engine/random'
import { add, exp, item, mul, sub, tensor, toFlat, type Value } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import { slot, useHeldRange } from '@lab/kit/plot/data'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { live, tex } from 'omai-render/maths'
import {
  DraggableLine,
  Equation,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  Toggle,
  usePlayback,
  useTokens,
  type ReadoutItem,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { useCallback, useEffect, useMemo, useState } from 'react'

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))
/** Non-finite values become gaps in lines. */
const gap = (v: number) => (Number.isFinite(v) ? v : Number.NaN)
const grid = (lo: number, hi: number, n: number) => Array.from({ length: n }, (_, i) => lo + ((hi - lo) * i) / (n - 1))
const fmt = (v: number) =>
  v === Infinity ? '∞' : Number.isFinite(v) ? formatNumber(Number(v.toPrecision(4))) : String(v)
const texNum = (v: number) => formatNumber(Number(v.toPrecision(3)))
/** A scalar function applied to every point of a value, the vectorised integrand quad takes. */
const vectorised =
  (f: (x: number) => number) =>
  (x: Value): Value =>
    tensor(toFlat(x).map(f))

/** A value found by a named method, e.g. "0.2258 (quadrature)". */
type MethodValue = { value: number; method: 'closed form' | 'quadrature'; converged: boolean }
function methodText(r: MethodValue): string {
  if (r.method === 'quadrature' && !r.converged)
    // A diverging integral (e.g. a Cauchy-like p against a normal q) leaves quadrature with a huge, unconverged value.
    return Math.abs(r.value) > 1e6 ? '∞ (quadrature diverges)' : `${fmt(r.value)} (quadrature, not converged)`
  return `${fmt(r.value)} (${r.method})`
}

/** The support of a univariate law as [lower, upper] (infinite ends allowed). */
function supportEnds(d: D.Distribution): [number, number] {
  const s = d.support
  switch (s.kind) {
    case 'positive':
    case 'nonNegative':
      return [0, Infinity]
    case 'unitInterval':
      return [0, 1]
    case 'interval':
      return [item(s.low), item(s.high)]
    case 'greaterThan':
      return [item(s.low), Infinity]
    case 'lessThan':
      return [-Infinity, item(s.high)]
    default:
      return [-Infinity, Infinity]
  }
}

/** ∫ h over [lo, hi] by adaptive quadrature (infinite ends mapped by quad); ∞ when h is +∞ at a node, NaN counts as 0. */
function integrate(h: (x: number) => number, lo: number, hi: number): { value: number; converged: boolean } {
  // A node where the integrand is +∞ (a > 0 where b = 0) makes the integral ∞: the supports differ.
  let infinite = false
  const r = quad(
    vectorised((x) => {
      const v = h(x)
      if (v === Infinity) infinite = true
      return Number.isFinite(v) ? v : 0
    }),
    lo,
    hi,
    { limit: 200 },
  )
  return infinite ? { value: Infinity, converged: true } : { value: item(r.value), converged: r.converged }
}

const logp = (d: D.Distribution, x: number) => item(d.logProb(x))

/** a(x) log(a(x)/b(x)): 0 where a = 0, ∞ where a > 0 and b = 0. */
function integrandAt(a: D.Distribution, b: D.Distribution, x: number): number {
  const la = logp(a, x)
  if (la === -Infinity) return 0
  const lb = logp(b, x)
  return Math.exp(la) * (la - lb)
}

/** KL(a ‖ b): the engine's closed form when there is one, else quadrature over the support of a. */
function klValue(a: D.Distribution, b: D.Distribution): MethodValue {
  try {
    return { value: item(D.klDivergence(a, b)), method: 'closed form', converged: true }
  } catch {
    const [lo, hi] = supportEnds(a)
    const r = integrate((x) => integrandAt(a, b, x), lo, hi)
    return { value: r.value, method: 'quadrature', converged: r.converged }
  }
}

/** A Monte Carlo estimate of KL(a ‖ b) (klMonteCarlo) with its standard error from the same draws. */
function klMc(a: D.Distribution, b: D.Distribution, k: Key, n: number) {
  const value = item(D.klMonteCarlo(a, b, k, n))
  // The same draws klMonteCarlo takes (reparameterised where the law has rsample), for the spread of the log-ratio.
  const x = a.hasRsample ? a.rsample(k, [n]) : a.sample(k, [n])
  const r = toFlat(sub(a.logProb(x), b.logProb(x)))
  const m = r.reduce((s, v) => s + v, 0) / n
  const variance = r.reduce((s, v) => s + (v - m) ** 2, 0) / Math.max(1, n - 1)
  return { value, standardError: Math.sqrt(variance / n) }
}

// ── Figure 1: the expected log-ratio ────────────────────────────────────────────────────────────────────────────────

type FamilyName = 'normal' | 'laplace' | 'studentT' | 'gamma' | 'beta' | 'mixture'
type FamilyValues = {
  family: FamilyName
  mu: number
  sigma: number
  loc: number
  b: number
  df: number
  scale: number
  shape: number
  rate: number
  a: number
  bb: number
  w: number
  m1: number
  m2: number
  sd: number
}
const FAMILY_OPTIONS: { value: FamilyName; label: string }[] = [
  { value: 'normal', label: 'Normal' },
  { value: 'laplace', label: 'Laplace' },
  { value: 'studentT', label: 'Student t' },
  { value: 'gamma', label: 'Gamma' },
  { value: 'beta', label: 'Beta' },
  { value: 'mixture', label: 'Two-component normal mixture' },
]
const familyDefaults = (family: FamilyName, mu: number, sigma: number): FamilyValues => ({
  family,
  mu,
  sigma,
  loc: 0,
  b: 1,
  df: 3,
  scale: 1,
  shape: 2,
  rate: 1,
  a: 2,
  bb: 3,
  w: 0.5,
  m1: -1.5,
  m2: 1.5,
  sd: 0.6,
})

/** Each family's distribution from its values. */
const MAKE: Record<FamilyName, (p: FamilyValues) => D.Distribution> = {
  normal: (p) => D.normal(p.mu, p.sigma),
  laplace: (p) => D.laplace(p.loc, p.b),
  studentT: (p) => D.studentT(p.df, p.loc, p.scale),
  gamma: (p) => D.gamma(p.shape, p.rate),
  beta: (p) => D.beta(p.a, p.bb),
  mixture: (p) => D.compose.mixture({ probs: [p.w, 1 - p.w] }, [D.normal(p.m1, p.sd), D.normal(p.m2, p.sd)]),
}

const FAMILY_TEX: Record<FamilyName, (p: FamilyValues) => string> = {
  normal: (p) => String.raw`\mathcal{N}(${texNum(p.mu)}, ${texNum(p.sigma)}^2)`,
  laplace: (p) => String.raw`\mathrm{Laplace}(${texNum(p.loc)}, ${texNum(p.b)})`,
  studentT: (p) => String.raw`t_{${texNum(p.df)}}(${texNum(p.loc)}, ${texNum(p.scale)})`,
  gamma: (p) => String.raw`\mathrm{Gamma}(${texNum(p.shape)}, ${texNum(p.rate)})`,
  beta: (p) => String.raw`\mathrm{Beta}(${texNum(p.a)}, ${texNum(p.bb)})`,
  mixture: (p) =>
    String.raw`${texNum(p.w)}\,\mathcal{N}(${texNum(p.m1)}, ${texNum(p.sd)}^2) + ${texNum(1 - p.w)}\,\mathcal{N}(${texNum(p.m2)}, ${texNum(p.sd)}^2)`,
}

/** The fields of one family, editing its values. */
function familyFields(name: string, v: FamilyValues, set: (next: FamilyValues) => void) {
  const f = (label: string, k: keyof Omit<FamilyValues, 'family'>, min: number, max: number) => (
    <NumberField
      key={`${name}-${k}`}
      label={`${name}: ${label}`}
      value={v[k]}
      onChange={(x) => set({ ...v, [k]: x })}
      min={min}
      max={max}
    />
  )
  const fields: Record<FamilyName, ReturnType<typeof f>[]> = {
    normal: [f('mean μ', 'mu', -4, 4), f('sd σ', 'sigma', 0.2, 3)],
    laplace: [f('location μ', 'loc', -4, 4), f('scale b', 'b', 0.2, 3)],
    studentT: [f('degrees of freedom ν', 'df', 1, 30), f('location μ', 'loc', -4, 4), f('scale σ', 'scale', 0.2, 3)],
    gamma: [f('shape k', 'shape', 0.5, 10), f('rate λ', 'rate', 0.2, 4)],
    beta: [f('α', 'a', 0.3, 8), f('β', 'bb', 0.3, 8)],
    mixture: [
      f('weight w of the left component', 'w', 0, 1),
      f('left mean μ₁', 'm1', -4, 4),
      f('right mean μ₂', 'm2', -4, 4),
      f('component sd σ', 'sd', 0.2, 2),
    ],
  }
  return (
    <>
      <Select
        label={`family of ${name}`}
        value={v.family}
        options={FAMILY_OPTIONS}
        onChange={(family) => set({ ...v, family })}
      />
      {fields[v.family]}
    </>
  )
}

/** The x window: both distributions' central 99.8%, clipped to the union of their supports. */
function windowOf(p: D.Distribution, q: D.Distribution): [number, number] {
  const ends = (d: D.Distribution) => {
    const [lo, hi] = supportEnds(d)
    return [Math.max(lo, item(d.ppf(0.001))), Math.min(hi, item(d.ppf(0.999)))] as const
  }
  const [a, b] = ends(p)
  const [c, e] = ends(q)
  const lo = Math.min(a, c)
  const hi = Math.max(b, e)
  const pad = 0.04 * (hi - lo)
  const sp = supportEnds(p)
  const sq = supportEnds(q)
  return [Math.max(lo - pad, Math.min(sp[0], sq[0])), Math.min(hi + pad, Math.max(sp[1], sq[1]))]
}

const DRAWS = [
  { value: 100, label: '100' },
  { value: 1000, label: '1 000' },
  { value: 10000, label: '10 000' },
]

/**
 * KL(p ‖ q) as the area under p log(p/q): two densities chosen from six families, the integrand of the chosen direction
 * split into its positive and negative parts, and the numbers that go with it (both directions, a Monte Carlo estimate,
 * the cross-entropy identity and the symmetric Jensen–Shannon divergence).
 */
function ExpectedLogRatio() {
  const t = useTokens()
  const [pv, setP] = useState<FamilyValues>(familyDefaults('mixture', 0, 1))
  const [qv, setQ] = useState<FamilyValues>(familyDefaults('normal', 0.5, 1.6))
  const [reverse, setReverse] = useState(false)
  const [draws, setDraws] = useState(1000)
  const [seed, setSeed] = useState(1)

  const pair = useMemo(() => {
    try {
      return { ok: true as const, p: MAKE[pv.family](pv), q: MAKE[qv.family](qv) }
    } catch (e) {
      return { ok: false as const, error: (e as Error).message }
    }
  }, [pv, qv])

  // The first argument of the chosen direction, a, against the second, b.
  const [aName, bName] = reverse ? ['q', 'p'] : ['p', 'q']
  const klLabel = `KL(${aName} ‖ ${bName})`

  const numbersOf = useMemo(() => {
    if (!pair.ok) return null
    const { p, q } = pair
    const [a, b] = reverse ? [q, p] : [p, q]
    const [alo, ahi] = supportEnds(a)
    // Jensen–Shannon: the mean of KL(p ‖ m) and KL(q ‖ m) for the even mixture m, over the union of the supports.
    const m = D.compose.mixture({ probs: [0.5, 0.5] }, [p, q])
    const [plo, phi] = supportEnds(p)
    const [qlo, qhi] = supportEnds(q)
    const js = integrate(
      (x) => 0.5 * integrandAt(p, m, x) + 0.5 * integrandAt(q, m, x),
      Math.min(plo, qlo),
      Math.max(phi, qhi),
    )
    let entropy: MethodValue
    try {
      entropy = {
        value: item(a.entropy()),
        method: a.name === 'mixture' ? 'quadrature' : 'closed form',
        converged: true,
      }
    } catch {
      const r = integrate(
        (x) => {
          const la = logp(a, x)
          return la === -Infinity ? 0 : -Math.exp(la) * la
        },
        alo,
        ahi,
      )
      entropy = { value: r.value, method: 'quadrature', converged: r.converged }
    }
    const cross = integrate(
      (x) => {
        const la = logp(a, x)
        return la === -Infinity ? 0 : -Math.exp(la) * logp(b, x)
      },
      alo,
      ahi,
    )
    let mc: { value: number; standardError: number } | null
    try {
      mc = klMc(a, b, keyFromPath(seed, 'kl'), draws)
    } catch {
      mc = null
    }
    return {
      pq: klValue(p, q),
      qp: klValue(q, p),
      entropy,
      cross: { value: cross.value, method: 'quadrature' as const, converged: cross.converged },
      js: js.value,
      mc,
    }
  }, [pair, reverse, seed, draws])

  const curves = useMemo(() => {
    if (!pair.ok) return null
    const { p, q } = pair
    const [lo, hi] = windowOf(p, q)
    const xs = grid(lo, hi, 801)
    const [a, b] = reverse ? [q, p] : [p, q]
    const f = xs.map((x) => integrandAt(a, b, x))
    const up = f.map((v) => (v > 0 && Number.isFinite(v) ? v : 0))
    const down = f.map((v) => (v < 0 ? v : 0))
    return {
      xs,
      pd: toFlat(p.prob(xs)).map(gap),
      qd: toFlat(q.prob(xs)).map(gap),
      f: f.map(gap),
      up,
      down,
      infinite: f.some((v) => v === Infinity),
      upArea: item(trapezoid(up, { x: xs })),
      downArea: item(trapezoid(down, { x: xs })),
    }
  }, [pair, reverse])
  const net = numbersOf ? (reverse ? numbersOf.qp : numbersOf.pq) : null
  const axisKey = `${pv.family}|${qv.family}|${reverse}`
  const xRange = useHeldRange(curves ? [curves.xs[0] ?? 0, curves.xs[curves.xs.length - 1] ?? 1] : [0, 1], axisKey)
  const dFit = useMemo((): [number, number] => {
    if (!curves) return [0, 1]
    const top = Math.max(0, ...curves.pd.filter(Number.isFinite), ...curves.qd.filter(Number.isFinite))
    return [0, 1.05 * Math.min(top, 50)]
  }, [curves])
  const dRange = useHeldRange(dFit, axisKey)
  const fFit = useMemo((): [number, number] => {
    if (!curves) return [-1, 1]
    const finite = curves.f.filter(Number.isFinite)
    const lo = Math.min(0, ...finite)
    const hi = Math.max(0, ...finite)
    const pad = 0.05 * (hi - lo || 1)
    return [lo - pad, Math.min(hi, 50) + pad]
  }, [curves])
  const fRange = useHeldRange(fFit, axisKey)

  const buildDensities = useCallback(
    (fig: Figure) =>
      cartesian(
        curves
          ? [
              lines([
                { name: 'p(x)', x: curves.xs, y: curves.pd, colour: slot(t, 0), area: 0.3 },
                { name: 'q(x)', x: curves.xs, y: curves.qd, colour: slot(t, 1), width: 2 },
              ]),
            ]
          : [],
        { figure: fig, x: { label: 'x', limits: xRange }, y: { label: 'density', limits: dRange } },
      ),
    [curves, xRange, dRange, t],
  )
  const buildIntegrand = useCallback(
    (fig: Figure) =>
      cartesian(
        curves
          ? [
              // The signed area (the r59 idiom): the positive and negative parts filled in their own colours.
              lines([
                {
                  name: `${aName} more probable`,
                  x: curves.xs,
                  y: curves.up,
                  colour: slot(t, 2),
                  area: 0.45,
                  width: 0,
                },
                {
                  name: `${aName} less probable`,
                  x: curves.xs,
                  y: curves.down,
                  colour: slot(t, 3),
                  area: 0.45,
                  width: 0,
                },
                { name: `${aName} log(${aName}/${bName})`, x: curves.xs, y: curves.f, colour: t.fg, width: 1.5 },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'x', limits: xRange },
          y: { label: `${aName} log(${aName}/${bName})${curves?.infinite ? ' (∞ where q = 0)' : ''}`, limits: fRange },
        },
      ),
    [curves, xRange, fRange, aName, bName, t],
  )

  const readouts: ReadoutItem[] = numbersOf
    ? [
        { label: 'KL(p ‖ q)', value: methodText(numbersOf.pq) },
        { label: 'KL(q ‖ p)', value: methodText(numbersOf.qp) },
        { label: 'Jensen–Shannon JS(p, q) (symmetric, ≤ log 2)', value: `${fmt(numbersOf.js)} (quadrature)` },
        {
          label: `${klLabel}, Monte Carlo, ${draws} draws from ${aName}`,
          value: numbersOf.mc
            ? `${fmt(numbersOf.mc.value)} ± ${fmt(numbersOf.mc.standardError)} (standard error)`
            : 'no draws for this family',
        },
        { label: `H(${aName})`, value: methodText(numbersOf.entropy) },
        { label: `cross-entropy H(${aName}, ${bName})`, value: methodText(numbersOf.cross) },
        ...(net ? [{ label: `H(${aName}) + ${klLabel}`, value: fmt(numbersOf.entropy.value + net.value) }] : []),
      ]
    : []

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="KL divergence is an expected log-ratio"
      purpose="KL(p ‖ q) = E_p[log p(X) − log q(X)] is the net signed area under p(x) log(p(x)/q(x)); it is never negative, zero only when p = q, and not symmetric."
      controls={
        <>
          {familyFields('p', pv, setP)}
          {familyFields('q', qv, setQ)}
          <Toggle label="reverse: KL(q ‖ p)" value={reverse} onChange={setReverse} />
          <Select label="Monte Carlo draws" value={draws} options={DRAWS} onChange={setDraws} />
          <NumberField label="seed" value={seed} onChange={setSeed} min={1} max={20} step={1} integer />
        </>
      }
      readouts={readouts}
      caption="The top panel shows the densities p (filled) and q. The bottom panel shows the integrand of the chosen direction: one colour where the first argument is more probable than the second (log-ratio above 0), the other where it is less. The net area is the KL divergence, and it is never negative. The reveal toggle swaps the roles of p and q and changes the value, because KL is not symmetric; the Jensen–Shannon divergence is. Where q ≈ 0 while p > 0 (a narrow or light-tailed q under a wide or heavy-tailed p, or q's support missing part of p's, e.g. a Gamma or Beta q under a Normal p) the log-ratio grows without bound and KL(p ‖ q) blows up, to ∞ when the supports differ. Pairs with a closed form (Normal, Laplace, Gamma or Beta with itself) are marked closed form; the others are integrated numerically. H(p, q) = H(p) + KL(p ‖ q) checks the cross-entropy identity. The axes hold while parameters move and refit when a family or the direction changes."
    >
      <div className="flex flex-col gap-2">
        <div className="flex flex-wrap gap-x-6 text-base">
          <Equation display={false}>{`p = ${FAMILY_TEX[pv.family](pv)}`}</Equation>
          <Equation display={false}>{`q = ${FAMILY_TEX[qv.family](qv)}`}</Equation>
        </div>
        {curves && net ? (
          <Equation>
            {tex`\mathrm{KL}(${aName} \,\|\, ${bName}) = \int ${aName}(x) \log \frac{${aName}(x)}{${bName}(x)}\, dx = ${live(curves.upArea, { digits: 4 })} ${live(curves.downArea, { digits: 4 })} = ${live(net.value, { digits: 4, strong: true })}`}
          </Equation>
        ) : null}
        {!pair.ok || !curves ? (
          <div className="text-sm text-muted-foreground">{pair.ok ? '' : pair.error}</div>
        ) : (
          <>
            <ResponsiveChart
              aspect={720 / 220}
              narrowAspect={1.6}
              build={buildDensities}
              group="kl-expected-log-ratio"
            />
            <ResponsiveChart
              aspect={720 / 220}
              narrowAspect={1.6}
              build={buildIntegrand}
              group="kl-expected-log-ratio"
            />
          </>
        )}
      </div>
    </FigureFrame>
  )
}

// ── Figure 2: forward against reverse ───────────────────────────────────────────────────────────────────────────────

const X_RANGE: [number, number] = [-8, 8]

/** A value that follows another after it has stopped changing for `ms` (the fits follow a drag once it rests). */
function useSettled<T>(value: T, ms = 250): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

type Fit = { loc: number; scale: number; steps: number }

/**
 * The best single normal for a bimodal mixture under each direction of KL, both fitted by L-BFGS on (μ, log σ) with
 * autodiff gradients through Gauss–Hermite expectations; the reverse fit's iterates are kept for the player.
 */
function ForwardReverse() {
  const t = useTokens()
  const [separation, setSeparation] = useState(4)
  const [weight, setWeight] = useState(0.5)
  const [sd, setSd] = useState(0.7)
  const [start, setStart] = useState(1)
  // Two L-BFGS fits per change, too slow for every pointer move: they follow once the inputs rest, while the start
  // curve moves with the pointer and the old fits are drawn faded.
  const inputs = useSettled({ separation, weight, sd, start })
  const stale =
    inputs.separation !== separation || inputs.weight !== weight || inputs.sd !== sd || inputs.start !== start

  const p = useMemo(
    () =>
      D.compose.mixture({ probs: [inputs.weight, 1 - inputs.weight] }, [
        D.normal(-inputs.separation / 2, inputs.sd),
        D.normal(inputs.separation / 2, inputs.sd),
      ]),
    [inputs],
  )
  const fits = useMemo(() => {
    const w = [inputs.weight, 1 - inputs.weight]
    const means = [-inputs.separation / 2, inputs.separation / 2]
    type Theta = { mu: Value; logSigma: Value }
    // KL(q ‖ p) = E_q[log q − log p], by 40-point Gauss–Hermite under q (differentiable in μ and σ).
    const reverseKl = (th: Theta) => {
      const q = D.normal(th.mu, exp(th.logSigma))
      return normalExpectation((x) => sub(q.logProb(x), p.logProb(x)), th.mu, exp(th.logSigma), 40)
    }
    // KL(p ‖ q) = Σ_k w_k E_{N(m_k, sd)}[log p − log q], each by Gauss–Hermite under its component.
    const forwardKl = (th: Theta) => {
      const q = D.normal(th.mu, exp(th.logSigma))
      let total: Value = tensor(0)
      means.forEach((m, k) => {
        total = add(
          total,
          mul(
            w[k] ?? 0,
            normalExpectation((x) => sub(p.logProb(x), q.logProb(x)), m, inputs.sd, 40),
          ),
        )
      })
      return total
    }
    const init = { mu: inputs.start, logSigma: 0 }
    const asFit = (r: ReturnType<typeof lbfgs>): Fit => {
      const x = r.x as unknown as Theta
      return { loc: item(x.mu), scale: Math.exp(item(x.logSigma)), steps: r.steps }
    }
    const forward = asFit(lbfgs(forwardKl, init))
    // The reverse fit as a steppable algorithm: every iterate's (μ, log σ) and objective, for the player.
    const path = Array.from(iterate(lbfgsAlgorithm(reverseKl, init), { maxSteps: 200 }), (s) => {
      // The flat vector follows the parameter tree's sorted keys: logSigma, then mu.
      const [logSigma, mu] = Array.from(s.state.x)
      return { loc: mu ?? Number.NaN, scale: Math.exp(logSigma ?? Number.NaN), objective: s.state.value }
    })
    const last = path[path.length - 1] ?? { loc: inputs.start, scale: 1, objective: Number.NaN }
    const reverse: Fit = { loc: last.loc, scale: last.scale, steps: path.length - 1 }
    const qf = D.normal(forward.loc, forward.scale)
    const qr = D.normal(reverse.loc, reverse.scale)
    return {
      forward,
      reverse,
      path,
      qf,
      qr,
      moments: { mean: item(p.mean()), sd: item(p.stddev()) },
      table: { ff: klValue(p, qf), fr: klValue(qf, p), rf: klValue(p, qr), rr: klValue(qr, p) },
    }
  }, [p, inputs])
  const pb = usePlayback(fits.path.length, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [fits, pause, seek])
  const step = clamp(pb.frame, 0, fits.path.length - 1)
  const at = fits.path[step] ?? { loc: start, scale: 1, objective: Number.NaN }

  const xs = useMemo(() => grid(X_RANGE[0], X_RANGE[1], 641), [])
  const curves = useMemo(
    () => ({
      p: toFlat(p.prob(xs)),
      forward: toFlat(fits.qf.prob(xs)),
      reverse: toFlat(fits.qr.prob(xs)),
    }),
    [xs, p, fits],
  )
  const startCurve = useMemo(() => toFlat(D.normal(start, 1).prob(xs)), [xs, start])
  const stepCurve = useMemo(() => toFlat(D.normal(at.loc, at.scale).prob(xs)), [xs, at])
  const yFit = useMemo(
    (): [number, number] => [0, 1.05 * Math.max(...curves.p, ...curves.forward, ...curves.reverse, ...startCurve)],
    [curves, startCurve],
  )
  const yRange = useHeldRange(yFit)
  const fade = stale ? 0.35 : 1
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'p (mixture)', x: xs, y: curves.p, colour: slot(t, 0), area: 0.3 },
            {
              name: 'q minimising KL(p ‖ q): forward, mode covering',
              x: xs,
              y: curves.forward,
              colour: slot(t, 1),
              width: 2,
              opacity: fade,
            },
            {
              name: 'q minimising KL(q ‖ p): reverse, mode seeking',
              x: xs,
              y: curves.reverse,
              colour: slot(t, 2),
              width: 2,
              opacity: fade,
            },
            { name: 'start N(μ₀, 1)', x: xs, y: startCurve, colour: t.muted, dash: 'dashed' },
            {
              name: 'reverse fit at the step shown',
              x: xs,
              y: stepCurve,
              colour: slot(t, 2),
              dash: 'dashed',
              width: 1,
              opacity: fade,
            },
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: X_RANGE }, y: { label: 'density', limits: yRange } },
      ),
    [xs, curves, startCurve, stepCurve, yRange, fade, t],
  )
  const { forward, reverse, table, moments } = fits
  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={pb}
      title="Forward against reverse KL: mode covering and mode seeking"
      purpose="The best single normal for a bimodal p depends on the direction: minimising KL(p ‖ q) covers both modes (it matches moments), minimising KL(q ‖ p) seeks one mode, chosen by the start."
      controls={
        <>
          <NumberField label="separation of the means" value={separation} onChange={setSeparation} min={0} max={8} />
          <NumberField label="weight of the left component" value={weight} onChange={setWeight} min={0.05} max={0.95} />
          <NumberField label="component sd" value={sd} onChange={setSd} min={0.3} max={1.5} />
          <NumberField label="start μ₀ (σ₀ = 1)" value={start} onChange={setStart} min={-6} max={6} />
        </>
      }
      readouts={[
        { label: 'forward fit q', value: `N(${fmt(forward.loc)}, ${fmt(forward.scale)}²), ${forward.steps} steps` },
        { label: 'moment match E_p[X], sd_p[X]', value: `${fmt(moments.mean)}, ${fmt(moments.sd)}` },
        { label: 'forward: KL(p ‖ q)', value: methodText(table.ff) },
        { label: 'forward: KL(q ‖ p)', value: methodText(table.fr) },
        { label: 'reverse fit q', value: `N(${fmt(reverse.loc)}, ${fmt(reverse.scale)}²), ${reverse.steps} steps` },
        {
          label: `reverse step ${step}`,
          value: `N(${fmt(at.loc)}, ${fmt(at.scale)}²), KL(q ‖ p) ${fmt(at.objective)}`,
        },
        { label: 'reverse: KL(p ‖ q)', value: methodText(table.rf) },
        { label: 'reverse: KL(q ‖ p)', value: methodText(table.rr) },
      ]}
      caption="Drag the start μ₀ on the chart (or type it): both fits begin at N(μ₀, 1). Minimising the forward KL(p ‖ q) = E_p[log p − log q] is maximum likelihood in the limit of many draws from p: q is charged wherever p has mass and q does not, so it spreads to cover both modes. Over normals the forward fit is moment matching, and it lands on the mean and sd of p from any start. Minimising the reverse KL(q ‖ p) = E_q[log q − log p], the objective of variational inference, charges q only where q itself has mass: putting mass between the modes, where p is small, costs a lot, while ignoring a mode costs nothing. The reverse fit therefore seeks one mode, and which one depends on the start. Each fit has the lower value of its own objective. Play from step 0 to watch the reverse fit's L-BFGS iterates (dashed) move from the start to its mode. Starting exactly at the centre of a symmetric p stalls at the saddle between the modes."
    >
      <div className="flex flex-col gap-2">
        <Player controller={pb} stamp={(f) => `${Math.min(f, fits.path.length - 1)} / ${fits.path.length - 1}`} />
        <ResponsiveChart
          aspect={720 / 300}
          narrowAspect={1.2}
          build={build}
          overlay={
            <DraggableLine
              axis="x"
              value={start}
              onChange={(s) => setStart(Math.round(s * 100) / 100)}
              min={-6}
              max={6}
              label="start μ₀"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}

// ── Figure 3: the closed forms against quadrature and Monte Carlo ───────────────────────────────────────────────────

const PAIRS: { label: string; p: D.Distribution; q: D.Distribution; continuous: boolean }[] = [
  { label: 'N(1, 2²) ‖ N(0, 1.5²)', p: D.normal(1, 2), q: D.normal(0, 1.5), continuous: true },
  { label: 'LogNormal(0.2, 0.7) ‖ LogNormal(0, 1)', p: D.logNormal(0.2, 0.7), q: D.logNormal(0, 1), continuous: true },
  { label: 'Beta(2, 3) ‖ Beta(1.5, 0.7)', p: D.beta(2, 3), q: D.beta(1.5, 0.7), continuous: true },
  { label: 'Gamma(2, 3) ‖ Gamma(1.5, 0.7)', p: D.gamma(2, 3), q: D.gamma(1.5, 0.7), continuous: true },
  { label: 'Exponential(2) ‖ Exponential(3.5)', p: D.exponential(2), q: D.exponential(3.5), continuous: true },
  { label: 'Poisson(2) ‖ Poisson(3.5)', p: D.poisson(2), q: D.poisson(3.5), continuous: false },
  {
    label: 'Bernoulli(0.3) ‖ Bernoulli(0.6)',
    p: D.bernoulli({ probs: 0.3 }),
    q: D.bernoulli({ probs: 0.6 }),
    continuous: false,
  },
  {
    label: 'Categorical(0.2, 0.5, 0.3) ‖ Categorical(0.4, 0.4, 0.2)',
    p: D.categorical({ probs: [0.2, 0.5, 0.3] }),
    q: D.categorical({ probs: [0.4, 0.4, 0.2] }),
    continuous: false,
  },
  {
    label: 'Dirichlet(2, 3, 1.5) ‖ Dirichlet(1, 1, 4)',
    p: D.dirichlet([2, 3, 1.5]),
    q: D.dirichlet([1, 1, 4]),
    continuous: false,
  },
]

/** Each closed form against quadrature (continuous univariate pairs) and a Monte Carlo estimate. */
function ClosedFormPairs() {
  const [draws, setDraws] = useState(10000)
  const [seed, setSeed] = useState(1)
  const rows = useMemo(
    () =>
      PAIRS.map(({ label, p, q, continuous }, i) => {
        const closed = item(D.klDivergence(p, q))
        const quadrature = continuous ? integrate((x) => integrandAt(p, q, x), ...supportEnds(p)).value : null
        const mc = klMc(p, q, foldIn(keyFromPath(seed, 'kl-pairs'), i), draws)
        return { label, closed, quadrature, mc, z: (mc.value - closed) / mc.standardError }
      }),
    [draws, seed],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="Closed-form KL pairs against quadrature and Monte Carlo"
      purpose="Every closed form agrees with quadrature to many digits and with a Monte Carlo estimate to within a few standard errors."
      controls={
        <>
          <Select label="Monte Carlo draws" value={draws} options={DRAWS} onChange={setDraws} />
          <NumberField label="seed" value={seed} onChange={setSeed} min={1} max={20} step={1} integer />
        </>
      }
      caption="klDivergence(p, q) dispatches on the two family names to a closed form. For continuous univariate pairs, quadrature of p log(p/q) should agree to many digits. The z column is (Monte Carlo − closed form) / standard error; |z| above about 3 would point at a wrong formula."
    >
      <table className="w-full text-xs">
        <thead className="text-muted-foreground">
          <tr>
            <th className="text-left font-normal">p ‖ q</th>
            <th className="text-right font-normal">closed form</th>
            <th className="text-right font-normal">quadrature</th>
            <th className="text-right font-normal">Monte Carlo ± se</th>
            <th className="text-right font-normal">z</th>
          </tr>
        </thead>
        <tbody className="font-mono tabular-nums">
          {rows.map((r) => (
            <tr key={r.label}>
              <td className="font-sans">{r.label}</td>
              <td className="text-right">{fmt(r.closed)}</td>
              <td className="text-right">
                {r.quadrature === null ? '—' : formatNumber(Number(r.quadrature.toPrecision(8)))}
              </td>
              <td className="text-right">
                {fmt(r.mc.value)} ± {fmt(r.mc.standardError)}
              </td>
              <td className="text-right">{r.z.toFixed(2)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </FigureFrame>
  )
}

export function KlSpecimen() {
  return (
    <>
      <ExpectedLogRatio />
      <ForwardReverse />
      <ClosedFormPairs />
    </>
  )
}
