import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, useHeldRange } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { zeroRange } from '../../_shared/figure'
import { beta } from 'omai-engine/dists'
import { lgamma } from 'omai-engine/numerics/special'
import { item, toFlat } from 'omai-engine/tensor'

const logBeta = (a: number, b: number) => item(lgamma(a)) + item(lgamma(b)) - item(lgamma(a + b))
/** log p(k successes in a given order out of n | Beta(1, 1) rate) = log B(1 + k, 1 + n − k). */
const logEvidence = (k: number, n: number) => logBeta(1 + k, 1 + n - k)

const X = Array.from({ length: 101 }, (_, i) => i / 100)
/** The grid kept off 0 and 1, where the Beta density of a rate with no successes (or failures) is finite. */
const X_INSIDE = X.map((r) => Math.min(Math.max(r, 1e-12), 1 - 1e-12))
/** The Beta(1 + k, 1 + n − k) posterior density of a rate after k successes in n trials. */
const density = (k: number, n: number) => toFlat(beta(1 + k, 1 + n - k).prob(X_INSIDE))

/** Bayesian model selection through a gate: the posterior probability that the treatment has an effect. */
export function TrialEvidence() {
  const t = useTokens()
  const { values, set } = useParams({ nc: 5, kc: 1, nt: 5, kt: 4 })
  const nc = values.nc
  const nt = values.nt
  const c = Math.min(values.kc, nc)
  const tr = Math.min(values.kt, nt)

  const effect = logEvidence(c, nc) + logEvidence(tr, nt)
  const none = logEvidence(c + tr, nc + nt)
  const pEffect = 1 / (1 + Math.exp(none - effect))

  const curves = useMemo(
    () => ({ control: density(c, nc), treated: density(tr, nt), shared: density(c + tr, nc + nt) }),
    [c, tr, nc, nt],
  )
  const yRange = useHeldRange(zeroRange([...curves.control, ...curves.treated, ...curves.shared]))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'control rate $\\rho_c$ (if effect)', x: X, y: curves.control, colour: t.tab0, width: 2 },
            { name: 'treated rate $\\rho_t$ (if effect)', x: X, y: curves.treated, colour: t.tab1, width: 2 },
            {
              name: 'shared rate $\\rho$ (if no effect)',
              x: X,
              y: curves.shared,
              colour: t.tab2,
              width: 2,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'recovery rate', limits: [0, 1] },
          y: { label: 'posterior density', limits: yRange },
        },
      ),
    [curves, yRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Does the treatment work?"
      caption="Set the size of each group and how many recovered. The gate's message to the selector is each sub-model's evidence, a ratio of Beta functions; the posterior probability of an effect follows from a prior of 0.5. The chart shows the posterior recovery rates under each sub-model: with an effect, the control rate (blue) and the treated rate (orange); without, the shared rate (green, dashed). The starting values are the Infer.NET tutorial's: 1 of 5 controls and 4 of 5 treated patients recovered."
      controls={
        <>
          <NumberField
            label="control group size"
            value={values.nc}
            onChange={(v) => set({ nc: v })}
            min={1}
            max={60}
            integer
            ladder={[5, 10, 20, 50]}
          />
          <NumberField
            label="controls recovered (at most the group size)"
            value={values.kc}
            onChange={(v) => set({ kc: v })}
            min={0}
            max={60}
            integer
          />
          <NumberField
            label="treated group size"
            value={values.nt}
            onChange={(v) => set({ nt: v })}
            min={1}
            max={60}
            integer
            ladder={[5, 10, 20, 50]}
          />
          <NumberField
            label="treated recovered (at most the group size)"
            value={values.kt}
            onChange={(v) => set({ kt: v })}
            min={0}
            max={60}
            integer
          />
        </>
      }
      readouts={[
        { label: 'recovered', value: `${c} of ${nc} controls, ${tr} of ${nt} treated` },
        { label: 'P(effect | data)', value: formatNumber(pEffect) },
        { label: 'log Bayes factor', value: formatNumber(effect - none) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} build={build} />
    </FigureFrame>
  )
}
