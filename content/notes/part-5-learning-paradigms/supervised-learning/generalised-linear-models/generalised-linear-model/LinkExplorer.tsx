import { useCallback, useMemo, useState } from 'react'
import { band, cartesian, histogram, lines, points } from 'omai-render/charts'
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
import { RESPONSE_FAMILIES, meanCurve, responseAt, type LinkName, type ResponseFamily } from '../_shared/glm'

const ETA = Array.from({ length: 241 }, (_, i) => -3 + (6 * i) / 240)

const LINK_LABELS: Partial<Record<LinkName, string>> = {
  identity: 'identity',
  log: 'log',
  logit: 'logit',
  probit: 'probit',
  cloglog: 'complementary log-log',
  cauchit: 'cauchit',
  inverse: 'inverse 1/μ',
  inverseSquared: 'inverse squared 1/μ²',
  sqrt: 'square root',
}

const FAMILY_NAMES = Object.keys(RESPONSE_FAMILIES) as ResponseFamily[]
const FAMILY_OPTIONS = FAMILY_NAMES.map((f) => ({ value: f, label: RESPONSE_FAMILIES[f].label }))
const linkOptions = (f: ResponseFamily) =>
  RESPONSE_FAMILIES[f].links.map((l) => ({
    value: l,
    label: l === RESPONSE_FAMILIES[f].canonical ? `${LINK_LABELS[l] ?? l} (canonical)` : (LINK_LABELS[l] ?? l),
  }))
const FIRST_LINKS = Object.fromEntries(FAMILY_NAMES.map((f) => [f, RESPONSE_FAMILIES[f].links[0]])) as Record<
  ResponseFamily,
  LinkName
>
const DISPERSIONS = Object.fromEntries(
  FAMILY_NAMES.map((f) => [f, RESPONSE_FAMILIES[f].dispersion?.value ?? 1]),
) as Record<ResponseFamily, number>

/** The y range of the mean panel for each family and link. */
function meanRange(f: ResponseFamily, link: LinkName): [number, number] {
  if (f === 'bernoulli') return [-0.05, 1.05]
  if (f === 'gaussian' && link === 'identity') return [-5, 5]
  return [0, 10]
}

/** Mean against linear predictor for six exponential-dispersion families, and the law of y at one predictor. */
export function LinkExplorer() {
  const t = useTokens()
  const { values, set } = useParams({ family: 'poisson' as ResponseFamily, eta: 0.5 })
  const [links, setLinks] = useState<Record<ResponseFamily, LinkName>>(FIRST_LINKS)
  const [dispersions, setDispersions] = useState<Record<ResponseFamily, number>>(DISPERSIONS)
  const family = values.family
  const spec = RESPONSE_FAMILIES[family]
  const link = links[family]
  const d = dispersions[family]
  const curve = useMemo(() => meanCurve(family, link, d, ETA), [family, link, d])
  const at = useMemo(() => responseAt(family, link, d, values.eta), [family, link, d, values.eta])
  const yRange = meanRange(family, link)

  const buildMean = useCallback(
    (fig: Figure) => {
      // The band is clamped to the axes (a fill reaching the edge reads correctly); the mean line is not, so it leaves
      // through the top instead of running flat along it (which read as a saturating mean). Lines clip at the plot.
      const clip = (v: number) => (Number.isNaN(v) ? v : Math.min(Math.max(v, yRange[0]), yRange[1]))
      const finite = (v: number) => (Number.isFinite(v) ? v : Number.NaN)
      return cartesian(
        [
          band([
            {
              name: 'μ ± 2 sd(y)',
              x: ETA,
              lower: curve.lower.map(clip),
              upper: curve.upper.map(clip),
              colour: t.tab0,
              opacity: 0.18,
            },
          ]),
          lines([{ name: 'mean μ = g⁻¹(η)', x: ETA, y: curve.mu.map(finite), colour: t.tab0, width: 2.5 }]),
          ...(at ? [points([{ x: [values.eta], y: [clip(at.mu)], colour: t.fg, symbol: 'diamond', size: 10 }])] : []),
        ],
        {
          figure: fig,
          x: { label: 'linear predictor η = xᵀβ', limits: [-3, 3] },
          y: { label: 'mean μ', limits: yRange },
        },
      )
    },
    [curve, at, values.eta, yRange, t],
  )

  const buildLaw = useCallback(
    (fig: Figure) => {
      if (!at) return cartesian([], { figure: fig, x: { label: 'y' }, y: { label: 'probability', limits: [0, 1] } })
      const top = Math.max(...at.probability) * 1.1
      const layer = spec.discrete
        ? histogram(at.support, {
            bins: at.support.flatMap((k) => [k - 0.4, k + 0.4]),
            weights: at.probability,
            name: 'P(y = k)',
            colour: t.tab1,
            opacity: 0.7,
          })
        : lines([{ name: 'density of y', x: at.support, y: at.probability, colour: t.tab1, width: 2.5, area: 0.2 }])
      const lo = at.support[0] ?? 0
      const hi = at.support[at.support.length - 1] ?? 1
      return cartesian(
        [layer, lines([{ name: 'mean', x: [at.mu, at.mu], y: [0, top], colour: t.fg, dash: 'dashed' }])],
        {
          figure: fig,
          x: { label: 'response y', limits: spec.discrete ? [lo - 0.6, hi + 0.6] : [lo, hi] },
          y: { label: spec.discrete ? 'probability' : 'density', limits: [0, top] },
        },
      )
    },
    [at, spec, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Links and variance functions"
      caption={
        <>
          Left: the mean μ = g⁻¹(η) of each family as a function of the linear predictor η, with a band two standard
          deviations of y either side; the band&apos;s width follows the variance function. Drag the vertical line to
          move η. Right: the distribution of y at that η. A link with a bounded range keeps the mean in the
          family&apos;s mean space for every η; the identity, square-root and inverse links leave it on part of the axis
          (the curve stops there). The readouts give the IRLS weight (dμ/dη)²/V(μ) that an observation at this η
          receives.
        </>
      }
      controls={
        <>
          <Select label="family" value={family} options={FAMILY_OPTIONS} onChange={(v) => set({ family: v })} />
          <Select
            key={family}
            label="link"
            value={link}
            options={linkOptions(family)}
            onChange={(v) => setLinks((ls) => ({ ...ls, [family]: v }))}
          />
          {spec.dispersion ? (
            <NumberField
              key={`d-${family}`}
              label={spec.dispersion.label}
              value={d}
              onChange={(v) => setDispersions((ds) => ({ ...ds, [family]: v }))}
              min={spec.dispersion.min}
              max={spec.dispersion.max}
              step={0.01}
            />
          ) : null}
          <NumberField label="η" value={values.eta} onChange={(v) => set({ eta: v })} min={-3} max={3} step={0.05} />
        </>
      }
      readouts={[
        { label: 'variance function V(μ)', value: spec.variance },
        { label: 'mean μ', value: at ? formatNumber(at.mu) : 'outside the mean space' },
        { label: 'var(y)', value: at ? formatNumber(at.variance) : '–' },
        { label: 'dμ/dη', value: at ? formatNumber(at.dmu) : '–' },
        { label: 'IRLS weight', value: at ? formatNumber(at.weight) : '–' },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 280}
          build={buildMean}
          overlay={
            <DraggableLine
              axis="x"
              value={values.eta}
              onChange={(v) => set({ eta: Math.round(Math.min(3, Math.max(-3, v)) * 20) / 20 })}
              min={-3}
              max={3}
              step={0.05}
              label="η"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildLaw} />
      </div>
    </FigureFrame>
  )
}
