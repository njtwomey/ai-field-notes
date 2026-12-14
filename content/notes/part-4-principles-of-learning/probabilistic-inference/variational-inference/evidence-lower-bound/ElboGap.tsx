import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { zeroRange } from '../../_shared/figure'
import { normal } from 'omai-engine/dists'
import { linspace, toFlat } from 'omai-engine/tensor'

const LOG_2PI = Math.log(2 * Math.PI)
const ZS_T = linspace(-4, 4, 321)
const ZS = toFlat(ZS_T)

/**
 * The model z ~ N(0, 1), x | z ~ N(z, 1) with one observation x, and a Gaussian q(z) = N(m, s²). The exact posterior is
 * N(x/2, 1/2) and the evidence is N(x | 0, 2), so every term of log p(x) = ELBO(q) + KL(q ‖ p(z | x)) is in closed form.
 */
export function ElboGap() {
  const t = useTokens()
  const { values: state, set } = useParams({ x: 1.5, m: -1, s: 1.2 })

  const r = useMemo(() => {
    const v = state.s ** 2
    const expectedLogLik = -0.5 * LOG_2PI - 0.5 * ((state.x - state.m) ** 2 + v)
    const klPrior = 0.5 * (v + state.m ** 2 - 1 - Math.log(v))
    const elbo = expectedLogLik - klPrior
    const logEvidence = -0.5 * Math.log(4 * Math.PI) - state.x ** 2 / 4
    const [pm, pv] = [state.x / 2, 0.5]
    const klPosterior = 0.5 * Math.log(pv / v) + (v + (state.m - pm) ** 2) / (2 * pv) - 0.5
    return { expectedLogLik, klPrior, elbo, logEvidence, klPosterior, pm, pv }
  }, [state.x, state.m, state.s])

  const curves = useMemo(
    () => ({
      prior: toFlat(normal(0, 1).prob(ZS_T)),
      posterior: toFlat(normal(r.pm, Math.sqrt(r.pv)).prob(ZS_T)),
      q: toFlat(normal(state.m, state.s).prob(ZS_T)),
    }),
    [r.pm, r.pv, state.m, state.s],
  )
  const yRange = useHeldRange(zeroRange([...curves.prior, ...curves.posterior, ...curves.q]))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'prior $p(z)$', x: ZS, y: curves.prior, colour: t.tab2, dash: 'dashed' },
            { name: 'posterior $p(z \\mid x)$', x: ZS, y: curves.posterior, colour: t.tab0, width: 2 },
            { name: '$q(z)$', x: ZS, y: curves.q, colour: t.tab1, area: true },
          ]),
        ],
        { figure: fig, x: { label: 'z', limits: [-4, 4] }, y: { label: 'density', limits: yRange } },
      ),
    [curves, yRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The gap between the ELBO and the evidence"
      caption="Prior $z \sim \mathcal{N}(0, 1)$, one observation $x \sim \mathcal{N}(z, 1)$, and a Gaussian approximation $q$. The evidence $\log p(x)$ does not depend on $q$. The ELBO is always below it, and the gap is exactly $\mathrm{KL}(q \,\|\, \text{posterior})$. Move $q$ with the slider or by dragging its mean, and widen or narrow it: the ELBO rises exactly as the KL falls, and the two meet when $q$ equals the posterior $\mathcal{N}(x/2, 1/2)$."
      controls={
        <>
          <NumberField
            label="observation $x$"
            value={state.x}
            onChange={(v) => set({ x: v })}
            min={-3}
            max={3}
            step={0.1}
          />
          <NumberField
            label="mean of $q$"
            value={state.m}
            onChange={(v) => set({ m: v })}
            min={-3}
            max={3}
            step={0.05}
          />
          <NumberField
            label="standard deviation of $q$"
            value={state.s}
            onChange={(v) => set({ s: v })}
            min={0.2}
            max={2}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: '$\\log p(x)$', value: formatNumber(r.logEvidence) },
        { label: 'ELBO', value: formatNumber(r.elbo) },
        { label: '$\\mathrm{KL}(q \\,\\|\\, \\text{posterior})$', value: formatNumber(r.klPosterior) },
        { label: 'ELBO + KL', value: formatNumber(r.elbo + r.klPosterior) },
        { label: '$\\mathbb{E}_q[\\log p(x \\mid z)]$', value: formatNumber(r.expectedLogLik) },
        { label: '$\\mathrm{KL}(q \\,\\|\\, \\text{prior})$', value: formatNumber(r.klPrior) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 300}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab3}
            axis="x"
            value={state.m}
            min={-3}
            max={3}
            step={0.05}
            label="mean of $q$"
            onChange={(v) => set({ m: Number((Math.round(v / 0.05) * 0.05).toFixed(2)) })}
          />
        }
      />
    </FigureFrame>
  )
}
