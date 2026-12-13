import { grad, gradCheck, numericalGradient } from 'omai-engine/autodiff'
import { entropy } from 'omai-engine/information'
import { truncatedNormalMoments } from 'omai-engine/message-passing'
import * as S from 'omai-engine/numerics/special'
import {
  div,
  item,
  linspace,
  logsumexp,
  softmax,
  sum,
  tensor,
  toFlat,
  type Tensor,
  type Value,
} from 'omai-engine/tensor'
import { useCallback, useMemo } from 'react'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { live, tex } from 'omai-render/maths'
import { Equation, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatValue } from '@lab/views/format'

/** n evenly spaced points from lo to hi, as numbers. */
const grid = (lo: number, hi: number, n: number) => toFlat(linspace(lo, hi, n))
/** A special function of one array of numbers, evaluated once on the whole array. */
const on = (f: (x: Value) => Value, xs: readonly number[]) => toFlat(f(tensor([...xs])) as Tensor)

/** The site's previous normal cdf: 0.5(1 + erf(z/√2)) with Abramowitz and Stegun 7.1.26 (absolute error 1.5e-7). */
function naiveNormalCdf(z: number): number {
  const x = z / Math.SQRT2
  const a = Math.abs(x)
  const t = 1 / (1 + 0.3275911 * a)
  const y =
    1 -
    ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a)
  return 0.5 * (1 + Math.sign(x) * y)
}

/** Replace non-finite values by NaN so lines break there instead of drawing to infinity. */
const finite = (v: number) => (Number.isFinite(v) ? v : NaN)

/**
 * The truncated-normal moment functions of expectation propagation, from omai-engine's truncatedNormalMoments: for a
 * standard normal restricted to (−t, ∞), v(t) = φ(t)/Φ(t) is its mean and w(t) = v(v + t) is one minus its variance;
 * the draw versions restrict it to (−ε − t, ε − t).
 */
const truncatedV = (t: number) => truncatedNormalMoments(0, 1, -t, Infinity).mean
const truncatedW = (t: number) => 1 - truncatedNormalMoments(0, 1, -t, Infinity).variance
const truncatedVDraw = (t: number, e: number) => truncatedNormalMoments(0, 1, -e - t, e - t).mean
const truncatedWDraw = (t: number, e: number) => 1 - truncatedNormalMoments(0, 1, -e - t, e - t).variance

/** A chart of named curves (palette slot each, optional dash) on given axes. */
type CurveSpec = { name: string; x: readonly number[]; y: readonly number[]; slot: number; dashed?: boolean }

// ── softplus ─────────────────────────────────────────────────────────────────────────────────────────────────────────

const SOFTPLUS_X = grid(-10, 10, 201)
const SOFTPLUS_Y = on(S.softplus, SOFTPLUS_X)

export function SoftplusSpecimen() {
  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'softplus', x: SOFTPLUS_X, y: SOFTPLUS_Y, colour: t.tab0 }])], {
        figure: fig,
        x: { label: 'x' },
        y: { label: 'softplus(x)' },
      }),
    [t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="softplus(x)"
      purpose="softplus(x) = log(1 + eˣ) is evaluated as max(x, 0) + log1p(e^(−|x|)), so it stays finite and accurate where eˣ overflows or 1 + eˣ rounds to 1."
      readouts={[
        { label: 'softplus(800)', value: formatValue(item(S.softplus(800))) },
        { label: 'log(1 + e⁸⁰⁰) (naive)', value: formatValue(Math.log(1 + Math.exp(800))) },
        { label: 'softplus(−40)', value: formatValue(item(S.softplus(-40))) },
        { label: 'log(1 + e⁻⁴⁰) (naive)', value: formatValue(Math.log(1 + Math.exp(-40))) },
      ]}
      caption="omai-engine's special.softplus. For large x, softplus(x) ≈ x; for very negative x, softplus(x) ≈ eˣ, which the naive form loses entirely once 1 + eˣ rounds to 1."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}

// ── Normal tail ──────────────────────────────────────────────────────────────────────────────────────────────────────

const TAIL_Z = grid(-40, 0, 401)
const ERROR_Z = grid(-8, 0, 161)

export function NormalTailSpecimen() {
  const t = useTokens()
  const curves = useMemo(() => {
    const logCdf = on(S.logNdtr, TAIL_Z)
    const cdf = on(S.ndtr, TAIL_Z)
    const logCdfError = on(S.logNdtr, ERROR_Z)
    return {
      logCdf: logCdf.map((v) => v / Math.LN10),
      cdf: cdf.map((v) => finite(Math.log10(v))),
      old: TAIL_Z.map((z) => finite(Math.log10(naiveNormalCdf(z)))),
      error: ERROR_Z.map((z, i) => {
        const r = Math.abs(naiveNormalCdf(z) / Math.exp(logCdfError[i] ?? 0) - 1)
        return r > 0 && Number.isFinite(r) ? r : NaN
      }),
    }
  }, [])
  const buildTop = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'log₁₀ Φ(z) from logNdtr', x: TAIL_Z, y: curves.logCdf, colour: t.tab0 },
            { name: 'log₁₀ ndtr(z)', x: TAIL_Z, y: curves.cdf, colour: t.tab1, dash: 'dashed' },
            { name: 'log₁₀ of the old A&S 7.1.26 Φ', x: TAIL_Z, y: curves.old, colour: t.tab2 },
          ]),
        ],
        { figure: fig, x: { label: 'z' }, y: { label: 'log₁₀ Φ(z)' } },
      ),
    [curves, t],
  )
  const buildBottom = useCallback(
    (fig: Figure) =>
      cartesian([lines([{ name: 'relative error of the old Φ', x: ERROR_Z, y: curves.error, colour: t.tab2 }])], {
        figure: fig,
        x: { label: 'z' },
        y: { label: 'relative error', scale: 'log' },
      }),
    [curves, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="log₁₀ Φ(z) in the far tail, and the old Φ's relative error"
      purpose="logNdtr never underflows and ndtr keeps full relative accuracy until it underflows near z = −37.5; the old A&S 7.1.26 formula, accurate only in absolute terms, loses relative accuracy steadily in the tail."
      readouts={[
        { label: 'Φ(−37)', value: formatValue(item(S.ndtr(-37))) },
        { label: 'log Φ(−1e5)', value: formatValue(item(S.logNdtr(-1e5))) },
        { label: 'old Φ(−6)', value: formatValue(naiveNormalCdf(-6)) },
        { label: 'Φ(−6)', value: formatValue(item(S.ndtr(-6))) },
      ]}
      caption="omai-engine's special.logNdtr and special.ndtr. Top: log₁₀ Φ on [−40, 0]; the curves overlap wherever they are defined, and the dashed ndtr ends where Φ underflows below the smallest double. Bottom: the old formula's relative error, from about 10⁻⁷ near 0 to about 10⁻² at z = −8: its error bound is absolute, so it says less and less about a small Φ."
    >
      <div className="flex w-full flex-col gap-2">
        <ResponsiveChart aspect={720 / 300} narrowAspect={1.3} build={buildTop} />
        <ResponsiveChart aspect={720 / 200} narrowAspect={2} build={buildBottom} />
      </div>
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------

const TRUNC_T = grid(-30, 8, 381)

export function TruncatedMomentsSpecimen() {
  const t = useTokens()
  const curves = useMemo(() => {
    // The same quantities from a naive ratio φ/Φ with the old Φ, which fails where Φ loses accuracy.
    const pdf = on(S.normalPdf, TRUNC_T)
    return {
      v: TRUNC_T.map((x) => truncatedV(x) + x),
      w: TRUNC_T.map(truncatedW),
      naive: TRUNC_T.map((x, i) => {
        const v = (pdf[i] ?? 0) / naiveNormalCdf(x)
        return finite(v * (v + x))
      }),
    }
  }, [])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'v(t) + t', x: TRUNC_T, y: curves.v, colour: t.tab0 },
            { name: 'w(t)', x: TRUNC_T, y: curves.w, colour: t.tab1 },
            { name: 'w(t), naive φ/Φ with the old Φ', x: TRUNC_T, y: curves.naive, colour: t.tab2, dash: 'dashed' },
          ]),
        ],
        { figure: fig, x: { label: 't' }, y: { label: 'value', limits: [-0.1, 1.2] } },
      ),
    [curves, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="v(t) + t and w(t)"
      purpose="The truncated-normal moment functions v = φ/Φ and w = v(v + t) are the mean and one minus the variance of a standard normal truncated to (−t, ∞); computed stably, they stay smooth far into the tail where the ratio φ/Φ breaks down."
      readouts={[
        { label: 'v(−30)', value: formatValue(truncatedV(-30)) },
        { label: 'w(−30)', value: formatValue(truncatedW(-30)) },
        { label: 'v_draw(3, ε = 0.5)', value: formatValue(truncatedVDraw(3, 0.5)) },
        { label: 'w_draw(3, ε = 0.5)', value: formatValue(truncatedWDraw(3, 0.5)) },
      ]}
      caption="v and w from omai-engine's truncatedNormalMoments (message-passing): the mean and variance of N(0, 1) restricted to (−t, ∞), and to (−ε − t, ε − t) for the draw versions. v(t) + t tends to 0 and w(t) to 1 as t → −∞ (v(t) ≈ −t there). The dashed naive w, computed from the old Φ, drifts below w from about t = −3 and blows up near t = −8. These functions update the moments in expectation propagation for probit factors (TrueSkill)."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------

const GAMMA_X = grid(-4.5, 6, 1051)

export function GammaFamilySpecimen() {
  const t = useTokens()
  const curves = useMemo(() => {
    const clip = (v: number) => (Math.abs(v) > 12 || !Number.isFinite(v) ? NaN : v)
    return {
      logGamma: on(S.lgamma, GAMMA_X).map(clip),
      digamma: on(S.digamma, GAMMA_X).map(clip),
      trigamma: on(S.trigamma, GAMMA_X).map(clip),
    }
  }, [])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'log |Γ(x)|', x: GAMMA_X, y: curves.logGamma, colour: t.tab0 },
            { name: 'ψ(x)', x: GAMMA_X, y: curves.digamma, colour: t.tab1 },
            { name: 'ψ₁(x)', x: GAMMA_X, y: curves.trigamma, colour: t.tab2 },
          ]),
        ],
        { figure: fig, x: { label: 'x' }, y: { label: 'value', limits: [-10, 12] } },
      ),
    [curves, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="log |Γ(x)|, ψ(x) and ψ₁(x)"
      purpose="ψ = (log Γ)′ and ψ₁ = ψ′ are defined across the poles of Γ at 0, −1, −2, …; negative x is reached by the reflection formula."
      caption="omai-engine's special.lgamma, digamma and trigamma. Each function is cut off where |value| > 12 so the poles show as gaps. ψ increases between poles and crosses zero once in each interval; ψ₁ is positive everywhere it is defined."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------

type Incomplete = 'gamma' | 'beta' | 'student'
const INCOMPLETE: { value: Incomplete; label: string }[] = [
  { value: 'gamma', label: 'P(a, x)' },
  { value: 'beta', label: 'I_x(a, b)' },
  { value: 'student', label: 'Student t quantile' },
]

const PURPOSES: Record<Incomplete, string> = {
  gamma: 'P(a, x) is the gamma(a) cdf at x: it rises from 0 to 1 near x = a, more steeply as a grows.',
  beta: 'I_x(a, b) is the beta(a, b) cdf at x: its shape follows where the beta density puts its mass.',
  student:
    'The t quantile is the inverse of the incomplete-beta t cdf: heavy tails at small ν, the normal quantile at ν = ∞.',
}

const SLOTS = (t: ReturnType<typeof useTokens>) => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4]

export function IncompleteGammaBetaSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ which: 'gamma' as Incomplete })
  const which = values.which
  const curves = useMemo((): CurveSpec[] => {
    if (which === 'gamma') {
      const xs = grid(0, 20, 401)
      return [0.5, 1, 3, 10].map((a, i) => ({
        name: `P(${a}, x)`,
        x: xs,
        y: xs.map((x) => item(S.gammainc(a, x))),
        slot: i,
      }))
    }
    if (which === 'beta') {
      const xs = grid(0, 1, 401)
      return (
        [
          [0.5, 0.5],
          [2, 5],
          [5, 1],
          [30, 30],
        ] as const
      ).map(([a, b], i) => ({ name: `I_x(${a}, ${b})`, x: xs, y: xs.map((x) => item(S.betainc(a, b, x))), slot: i }))
    }
    const ps = grid(0.001, 0.999, 400)
    return [0.5, 1, 3, 30, Infinity].map((v, i) => ({
      name: `t quantile, ν = ${v === Infinity ? '∞' : v}`,
      x: ps,
      // stdtrit has no ν = ∞ case: there the t quantile is the normal quantile ndtri.
      y: ps.map((p) => finite(item(v === Infinity ? S.ndtri(p) : S.stdtrit(v, p)))),
      slot: i,
    }))
  }, [which])
  const build = useCallback(
    (fig: Figure) => {
      const colours = SLOTS(t)
      return cartesian(
        [lines(curves.map((c) => ({ name: c.name, x: c.x, y: c.y, colour: colours[c.slot] ?? t.fg })))],
        {
          figure: fig,
          x: { label: which === 'student' ? 'p' : 'x' },
          y: { label: which === 'student' ? 'quantile' : 'cdf', limits: which === 'student' ? [-8, 8] : [0, 1] },
        },
      )
    },
    [curves, which, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Regularised incomplete functions and t quantiles"
      purpose={PURPOSES[which]}
      controls={<Select label="function" value={which} options={INCOMPLETE} onChange={(v) => set({ which: v })} />}
      caption="omai-engine's special.gammainc, betainc and stdtrit (ndtri at ν = ∞)."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------

const LOGITS = [2, 1, 0.5, -1, -3]
const LOGIT_NAMES = LOGITS.map((l) => `x = ${l}`)
const LOGIT_INDEX = LOGITS.map((_, i) => i)

export function SoftmaxSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ logT: -0.5 })
  const temperature = Math.exp(values.logT)
  const p = useMemo(() => toFlat(softmax(div(tensor(LOGITS), temperature))), [temperature])
  const lse = item(logsumexp(div(tensor(LOGITS), temperature)))
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(LOGIT_INDEX, {
            bins: LOGIT_INDEX.flatMap((k) => [k - 0.35, k + 0.35]),
            weights: p,
            name: 'softmax(x/T)',
            colour: t.tab0,
            opacity: 1,
          }),
        ],
        {
          figure: fig,
          x: { label: 'class', limits: [-0.5, LOGITS.length - 0.5], format: (v: number) => LOGIT_NAMES[v] ?? '' },
          y: { label: 'probability', limits: [0, 1] },
          legend: false,
        },
      ),
    [p, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="softmax(x/T) of five logits"
      purpose="Dividing the logits by a temperature T sharpens softmax towards one-hot at the largest logit as T → 0 and flattens it towards uniform as T → ∞; the order never changes."
      controls={
        <div className="flex w-full flex-col gap-3">
          <Equation>
            {tex`p_1 = \frac{e^{x_1/T}}{\sum_j e^{x_j/T}} = \exp\Big(\frac{2}{${live(temperature, { digits: 3 })}} - ${live(lse, { digits: 4 })}\Big) = ${live(p[0] ?? 0, { digits: 4, strong: true })}`}
          </Equation>
          <NumberField
            label="log T"
            value={values.logT}
            onChange={(v) => set({ logT: v })}
            min={-3}
            max={3}
            step={0.01}
            format={(v) => `${v.toFixed(2)} (T = ${Math.exp(v).toPrecision(3)})`}
          />
        </div>
      }
      readouts={[{ label: 'entropy (nats; uniform log 5 = 1.609)', value: formatValue(item(entropy(p))) }]}
      caption="omai-engine's tensor softmax and logsumexp, and information.entropy. The denominator is computed as logsumexp(x/T), so a tiny T, which makes x/T huge, never overflows. Slide log T left to concentrate the mass on x = 2, right to spread it out."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}

// ---------------------------------------------------------------------------------------------------------------------

/** Plot ranges for the derivative specimen, inside each function's domain. */
const DOMAINS = {
  erf: [-3, 3],
  erfc: [-3, 3],
  erfcx: [-2, 6],
  erfinv: [-0.99, 0.99],
  erfcinv: [0.01, 1.99],
  normalPdf: [-4, 4],
  normalLogPdf: [-4, 4],
  ndtr: [-4, 4],
  logNdtr: [-10, 4],
  ndtri: [0.005, 0.995],
  lgamma: [0.1, 6],
  gamma: [0.2, 5],
  digamma: [0.2, 6],
  trigamma: [0.3, 6],
  lfactorial: [0, 10],
  softplus: [-6, 6],
  expit: [-6, 6],
  logSigmoid: [-6, 6],
  logit: [0.01, 0.99],
  log1mexp: [-6, -0.02],
  log1pexp: [-6, 6],
} satisfies Record<string, [number, number]>
type PrimitiveName = keyof typeof DOMAINS
const PRIMITIVES = Object.keys(DOMAINS) as PrimitiveName[]
const UNARIES: Record<PrimitiveName, (x: Value) => Value> = {
  erf: S.erf,
  erfc: S.erfc,
  erfcx: S.erfcx,
  erfinv: S.erfinv,
  erfcinv: S.erfcinv,
  normalPdf: (x) => S.normalPdf(x),
  normalLogPdf: (x) => S.normalLogPdf(x),
  ndtr: S.ndtr,
  logNdtr: S.logNdtr,
  ndtri: S.ndtri,
  lgamma: S.lgamma,
  gamma: S.gamma,
  digamma: S.digamma,
  trigamma: S.trigamma,
  lfactorial: S.lfactorial,
  softplus: S.softplus,
  expit: S.expit,
  logSigmoid: S.logSigmoid,
  logit: S.logit,
  log1mexp: S.log1mexp,
  log1pexp: S.log1pexp,
}

export function DerivativeKernelsSpecimen() {
  const t = useTokens()
  const { values, set } = useParams({ name: 'ndtr' as PrimitiveName })
  const name = values.name
  const r = useMemo(() => {
    const f = UNARIES[name]
    const [lo, hi] = DOMAINS[name]
    // One call on the whole grid (a tensor), and one backward sweep for f′ at every grid point: for an elementwise f,
    // the gradient of Σ f(x) is f′ at each element.
    const sumF = (v: Value) => sum(f(v))
    const derivative = grad(sumF)
    const x = linspace(lo, hi, 241)
    // gradCheck compares the tape's gradient with central differences, element by element, at interior grid points.
    const fdx = grid(lo, hi, 25).slice(1, -1)
    const check = gradCheck(sumF, tensor(fdx), { eps: 1e-5 })
    return {
      xs: toFlat(x),
      ys: toFlat(f(x) as Tensor).map(finite),
      dys: toFlat(derivative(x) as Tensor).map(finite),
      fdx,
      fdy: toFlat(numericalGradient(sumF, tensor(fdx), 1e-5)),
      worst: check.maxRelError,
    }
  }, [name])
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name, x: r.xs, y: r.ys, colour: t.tab0 },
            { name: `d${name}/dx (tape)`, x: r.xs, y: r.dys, colour: t.tab1 },
          ]),
          points([{ name: 'central difference', x: r.fdx, y: r.fdy, colour: t.tab1 }]),
        ],
        { figure: fig, x: { label: 'x' }, y: { label: 'value' } },
      ),
    [r, name, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      id="primitive-derivative"
      title="A primitive and its derivative"
      purpose="Every one-argument special function carries its derivative rule: grad of Σ f(x) over a grid tensor gives f′ at every point in one backward sweep, matching central differences."
      controls={<Select label="primitive" value={name} options={PRIMITIVES} onChange={(v) => set({ name: v })} />}
      readouts={[
        { label: 'function', value: `${name} on [${DOMAINS[name].join(', ')}]` },
        { label: 'gradCheck: largest relative gap, tape vs central difference', value: formatValue(r.worst) },
      ]}
      caption="omai-engine's numerics/special functions differentiated by autodiff grad and checked by gradCheck. The dots are central differences at 23 interior points; they sit on the tape's derivative curve. Pick another primitive to check its rule."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
