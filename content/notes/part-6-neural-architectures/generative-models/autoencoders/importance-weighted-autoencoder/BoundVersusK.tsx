import { useCallback, useMemo } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { normal } from 'omai-engine/dists'
import { linspace, toFlat } from 'omai-engine/tensor'
import { importanceBoundStudy } from '../_shared/importance-bound'

const X = 1
const WEIGHT = 2
const NOISE = 0.5
const REPEATS = 400
const SHOWN = 10
const Z = toFlat(linspace(-1.5, 2, 351))

/**
 * The importance-weighted bound L_K of a one-dimensional linear-Gaussian model at one data point, against K, for an
 * encoder q(z | x) set by the reader; and ten draws from q with their normalised importance weights.
 */
export function BoundVersusK() {
  const t = useTokens()
  const { values, set } = useParams({ mean: 0.2, sd: 0.4, kMax: 100, seed: 0 })
  const { mean, sd, kMax, seed } = values

  const study = useMemo(
    () =>
      importanceBoundStudy({
        x: X,
        weight: WEIGHT,
        noise: NOISE,
        mean,
        sd,
        kMax: Math.max(SHOWN, kMax),
        repeats: REPEATS,
        seed,
      }),
    [mean, sd, kMax, seed],
  )
  const densities = useMemo(
    () => ({
      posterior: Array.from(toFlat(normal(study.posteriorMean, study.posteriorSd).prob(Z))),
      encoder: Array.from(toFlat(normal(mean, sd).prob(Z))),
    }),
    [study, mean, sd],
  )
  const shown = useMemo(() => {
    const z = study.draws.slice(0, SHOWN)
    const lw = study.logWeights.slice(0, SHOWN)
    const top = Math.max(...lw)
    const e = lw.map((v) => Math.exp(v - top))
    const total = e.reduce((a, b) => a + b, 0)
    return { z, weights: e.map((v) => v / total) }
  }, [study])

  const buildDensities = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true posterior $p(z \\mid x)$', x: Z, y: densities.posterior, colour: t.fg },
            { name: 'encoder $q(z \\mid x)$', x: Z, y: densities.encoder, colour: t.tab0 },
          ]),
          points([
            {
              name: `${SHOWN} draws from $q$, area $\\propto$ normalised weight`,
              x: shown.z,
              y: shown.z.map(() => 0.05),
              sizes: shown.weights,
              sizeRange: [2, 22],
              colour: t.tab1,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'posterior, encoder and weighted draws',
          x: { label: 'latent $z$', limits: [-1.5, 2] },
          y: { label: 'density', limits: [0, 1.9] },
        },
      ),
    [densities, shown, t],
  )
  const ks = study.ks.filter((k) => k <= kMax)
  const buildBound = useCallback(
    (fig: Figure) => {
      const n = ks.length
      const b = study.bound.slice(0, n)
      const sp = study.spread.slice(0, n)
      const lo = Math.min(study.elbo, ...b.map((v, i) => v - (sp[i] ?? 0)))
      return cartesian(
        [
          band([
            {
              name: 'one estimate $\\pm$ its standard deviation',
              x: ks,
              lower: b.map((v, i) => v - (sp[i] ?? 0)),
              upper: b.map((v, i) => v + (sp[i] ?? 0)),
              colour: t.tab0,
              opacity: 0.15,
            },
          ]),
          lines([
            { name: 'bound $L_K$ (mean over 400 sets of draws)', x: ks, y: b, colour: t.tab0 },
            {
              name: '$\\log p(x)$',
              x: [1, Math.max(2, kMax)],
              y: [study.logEvidence, study.logEvidence],
              colour: t.fg,
              dash: 'dashed',
              width: 1,
            },
            {
              name: 'ELBO = $L_1$',
              x: [1, Math.max(2, kMax)],
              y: [study.elbo, study.elbo],
              colour: t.muted,
              dash: 'dotted',
              width: 1,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'bound against the number of samples',
          x: { label: 'samples $K$', scale: 'log', limits: [1, Math.max(2, kMax)] },
          y: { label: 'nats', limits: [Math.max(lo, study.logEvidence - 4) - 0.1, study.logEvidence + 0.6] },
        },
      )
    },
    [ks, study, kMax, t],
  )

  const last = ks.length - 1
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The importance-weighted bound tightens with $K$"
      caption={`A model with prior $p(z) = \\mathcal{N}(0, 1)$ and decoder $p(x \\mid z) = \\mathcal{N}(2z, 0.5^2)$ observes $x = 1$, so $\\log p(x) = \\log \\mathcal{N}(1; 0, 4.25)$ = ${formatNumber(study.logEvidence, { digits: 4 })} and the posterior is $\\mathcal{N}(0.471, 0.243^2)$ (ink). The encoder $q(z \\mid x)$ (blue) is set by the two fields. Left: ten draws $z_k$ from $q$, each drawn with area proportional to its normalised weight $w_k / \\sum w$, where $w_k = p(x, z_k) / q(z_k \\mid x)$; draws where $q$ puts too much mass relative to the posterior get small weights. Right: $L_K = \\mathbb{E}[\\log (1/K) \\sum_k w_k]$, estimated from ${REPEATS} independent sets of $K$ draws, with the band showing the spread of a single estimate. $L_1$ is the ELBO; $L_K$ rises with $K$ towards $\\log p(x)$, and the spread of one estimate shrinks. Setting $q$ to the posterior makes every weight equal to $p(x)$, and then $L_K = \\log p(x)$ for every $K$.`}
      controls={
        <>
          <NumberField
            label="encoder mean $m$"
            value={mean}
            onChange={(v) => set({ mean: Math.min(1.5, Math.max(-1, v)) })}
            min={-1}
            max={1.5}
            step={0.01}
            ladder={[0, 0.2, 0.471]}
          />
          <NumberField
            label="encoder standard deviation"
            value={sd}
            onChange={(v) => set({ sd: Math.min(1.5, Math.max(0.05, v)) })}
            min={0.05}
            max={1.5}
            step={0.01}
            ladder={[0.1, 0.243, 0.4, 1]}
          />
          <NumberField
            label="largest $K$"
            value={kMax}
            onChange={(v) => set({ kMax: Math.min(1000, Math.max(10, Math.round(v))) })}
            min={10}
            max={1000}
            step={10}
            integer
            ladder={[10, 100, 1000]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: Math.max(0, Math.round(v)) })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: '$\\log p(x)$', value: formatNumber(study.logEvidence, { digits: 4 }) },
        { label: 'ELBO = $L_1$', value: formatNumber(study.elbo, { digits: 4 }) },
        { label: `$L_{${ks[last] ?? kMax}}$`, value: formatNumber(study.bound[last] ?? NaN, { digits: 4 }) },
        {
          label: 'gap $\\log p(x) - L_K$',
          value: formatNumber(study.logEvidence - (study.bound[last] ?? NaN), { digits: 3 }),
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={1.3} build={buildDensities} />
        <ResponsiveChart className="min-w-0" aspect={1.3} build={buildBound} />
      </div>
    </FigureFrame>
  )
}
