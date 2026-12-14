import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, useHeldRange } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { zeroRange } from '../../_shared/figure'
import { gaussPdf, grid } from '../_shared/gaussian'
import { exactS, vmp } from '../_shared/product'

const S = grid(-4, 4, 401)

/** The product factor z = s·t: the exact posterior of s, its moment-matched Gaussian and the variational solution. */
export function ProductFactor() {
  const t = useTokens()
  const { values, set } = useParams({ mt: 0.3, z: 1.5, noise: 0.1 })

  const { curves, exact, fit } = useMemo(() => {
    const p = { ms: 0, vs: 1, mt: values.mt, vt: 1, zObs: values.z, noiseVar: values.noise }
    const exact = exactS(p, S)
    const fit = vmp(p)
    return {
      exact,
      fit,
      curves: {
        exact: exact.density,
        matched: S.map((s) => gaussPdf(s, exact.mean, exact.variance)),
        vmp: S.map((s) => gaussPdf(s, fit.s.mean, fit.s.variance)),
        prior: S.map((s) => gaussPdf(s, 0, 1)),
      },
    }
  }, [values.mt, values.z, values.noise])

  const yRange = useHeldRange(zeroRange([...curves.exact, ...curves.matched, ...curves.vmp, ...curves.prior]))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'exact posterior of $s$', x: S, y: curves.exact, colour: t.tab0, width: 2, area: 0.2 },
            {
              name: 'moment-matched Gaussian (EP-style)',
              x: S,
              y: curves.matched,
              colour: t.tab1,
              width: 2,
              dash: 'dashed',
            },
            { name: 'variational $q(s)$ (VMP)', x: S, y: curves.vmp, colour: t.tab2, width: 2 },
            { name: 'prior of $s$', x: S, y: curves.prior, colour: t.muted, width: 1, opacity: 0.7 },
          ]),
        ],
        { figure: fig, x: { label: 'user trait s', limits: [-4, 4] }, y: { label: 'density', limits: yRange } },
      ),
    [curves, yRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One user trait times one item trait"
      caption="A user trait $s$ and an item trait $t$ both start as $\mathcal{N}(0, 1)$ and $\mathcal{N}(m_t, 1)$; their product $z = s \cdot t$ is observed with Gaussian noise. The exact posterior of $s$ (blue, shaded) is bimodal when the sign of $t$ is uncertain: a positive $z$ fits $s$ and $t$ both positive or both negative. The moment-matched Gaussian (orange, dashed) covers both modes and becomes wider than the prior (grey). The variational solution (green) picks one mode and is narrow. With $m_t = 0$ nothing prefers either sign, the variational solution is stuck at $s = 0$, and only a small asymmetry in the prior of $t$ lets it choose."
      controls={
        <>
          <NumberField
            label="prior mean of $t$, $m_t$"
            value={values.mt}
            onChange={(v) => set({ mt: v })}
            min={-1.5}
            max={1.5}
            step={0.05}
            format={(v) => v.toFixed(2)}
          />
          <NumberField
            label="observed product $z$"
            value={values.z}
            onChange={(v) => set({ z: v })}
            min={-3}
            max={3}
            step={0.1}
            format={(v) => v.toFixed(1)}
          />
          <NumberField
            label="noise variance"
            value={values.noise}
            onChange={(v) => set({ noise: v })}
            min={0.02}
            max={2}
            step={0.02}
            format={(v) => v.toFixed(2)}
          />
        </>
      }
      readouts={[
        { label: 'exact mean, sd', value: `${formatNumber(exact.mean)}, ${formatNumber(Math.sqrt(exact.variance))}` },
        { label: 'VMP mean, sd', value: `${formatNumber(fit.s.mean)}, ${formatNumber(Math.sqrt(fit.s.variance))}` },
        { label: 'VMP mean of t', value: formatNumber(fit.t.mean) },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} build={build} />
    </FigureFrame>
  )
}
