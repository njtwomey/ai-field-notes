import { useCallback, useMemo } from 'react'
import { binaryEntropy, rateDistortionCurve } from 'omai-engine/information'
import { item, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const h2 = (p: number) => item(binaryEntropy(p, { base: 2 }))

export function RateDistortionExplorer() {
  const { values, set } = useParams({ p: 0.3 })
  const tokens = useTokens()
  const { p } = values

  const curve = useMemo(() => {
    const betas = Array.from({ length: 60 }, (_, i) => 0.05 * 1.12 ** i)
    const points = rateDistortionCurve(
      [1 - p, p],
      [
        [0, 1],
        [1, 0],
      ],
      betas,
      { base: 2 },
    )
    return {
      rate: points.map((q) => q.rate),
      distortion: points.map((q) => q.distortion),
      converged: points.every((q) => q.converged),
    }
  }, [p])

  const closed = useMemo(() => {
    const maxD = Math.min(p, 1 - p)
    const ds = Array.from({ length: 200 }, (_, i) => (maxD * i) / 199)
    const hp = h2(p)
    return {
      x: ds,
      y: toFlat(binaryEntropy(ds, { base: 2 })).map((hd) => Math.max(0, hp - hd)),
    }
  }, [p])

  const scatter = useMemo(
    () => ({
      x: curve.distortion,
      y: curve.rate,
    }),
    [curve],
  )

  const entropyH = h2(p)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'Analytical $R(D) = H(p) - H(D)$', x: closed.x, y: closed.y, colour: tokens.tab1 }]),
          points([
            { name: 'Blahut–Arimoto numerical points', x: scatter.x, y: scatter.y, colour: tokens.tab0, size: 5 },
          ]),
        ],
        {
          figure: fig,
          title: 'Rate-distortion trade-off $R(D)$',
          x: { label: 'distortion budget $D$', limits: [0, Math.min(p, 1 - p) * 1.05] },
          y: { label: 'minimum rate $R(D)$ (bits)', limits: [0, entropyH * 1.05] },
        },
      ),
    [closed, scatter, p, entropyH, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Rate–distortion curve of a binary source under Hamming distortion"
      purpose="Explore the fundamental trade-off between lossy compression rate R and fidelity distortion D using the Blahut–Arimoto algorithm."
      caption="Each scatter point is computed by the Blahut–Arimoto rate-distortion algorithm at Lagrange multiplier slope $-\beta$. The curve matches Shannon's analytical solution $R(D) = H_2(p) - H_2(D)$ for binary memoryless sources up to $D_{\max} = \min(p, 1 - p)$. At zero distortion $D = 0$, lossy compression recovers the lossless entropy rate $R = H(p)$."
      controls={
        <NumberField
          label="Bernoulli source parameter $p = P(X = 1)$"
          value={p}
          onChange={(v) => set({ p: v })}
          min={0.02}
          max={0.5}
          step={0.01}
        />
      }
      readouts={[
        { label: 'lossless rate $R(0) = H(p)$', value: `${formatNumber(entropyH)} bits` },
        { label: 'max distortion $D_{\\max}$', value: formatNumber(Math.min(p, 1 - p)) },
        { label: 'evaluated points', value: scatter.x.length },
        { label: 'converged', value: String(curve.converged) },
      ]}
    >
      <ResponsiveChart aspect={1.8} narrowAspect={1.3} build={build} />
    </FigureFrame>
  )
}
