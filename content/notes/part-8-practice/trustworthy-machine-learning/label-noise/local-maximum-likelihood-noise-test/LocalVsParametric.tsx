import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  asymmetricXor,
  boundaryLine,
  corrupt,
  fitLogistic,
  localTest,
  parametricTest,
  xorAnchors,
  xorBoundary,
} from '../_shared/noiseTests'

const BOUNDARY = xorBoundary()
const XS = [-5, 7]
const SHOWN = 500
const pValue = (p: number) => (p < 1e-4 ? '< 0.0001' : formatNumber(p))

/**
 * The asymmetric XOR data of Yang et al. (2024). The same anchors (true posterior 1/2) feed the parametric test
 * (global logistic regression) and the local-likelihood test (local linear logistic regression at each anchor).
 */
export function LocalVsParametric() {
  const t = useTokens()
  const { values, set } = useParams({ alpha: 0, beta: 0.1, n: 1000, k: 8, h: 1, seed: 3 })
  const { alpha, beta, n, k, h, seed } = values

  const sample = useMemo(() => asymmetricXor(n, seed), [n, seed])
  const noisy = useMemo(() => corrupt(sample, alpha, beta), [sample, alpha, beta])
  const anchors = useMemo(() => xorAnchors(k, seed + 11), [k, seed])
  const fit = useMemo(() => fitLogistic(sample.X, noisy), [sample, noisy])
  const par = useMemo(() => parametricTest(fit, anchors), [fit, anchors])
  const loc = useMemo(() => localTest(sample.X, noisy, anchors, h), [sample, noisy, anchors, h])

  const build = useCallback(
    (fig: Figure) => {
      const X = sample.X.slice(0, SHOWN)
      const group = noisy.slice(0, SHOWN)
      return cartesian(
        [
          points([
            {
              name: 'true boundary',
              x: BOUNDARY.map((p) => p[0]),
              y: BOUNDARY.map((p) => p[1]),
              colour: t.muted,
              size: 3,
            },
            ...[0, 1].map((c) => ({
              name: `noisy label ${c}`,
              x: X.filter((_, i) => group[i] === c).map((p) => p[0]),
              y: X.filter((_, i) => group[i] === c).map((p) => p[1]),
              colour: c === 1 ? t.tab1 : t.tab0,
              size: 5,
            })),
          ]),
          lines([{ name: 'logistic regression boundary', x: XS, y: boundaryLine(fit.theta, XS), colour: t.tab2 }]),
          points([
            {
              name: 'anchors',
              x: anchors.map((a) => a[0]),
              y: anchors.map((a) => a[1]),
              colour: t.fg,
              size: 9,
              outline: true,
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-5, 7] },
          y: { label: '$x_2$', limits: [-5, 7] },
        },
      )
    },
    [sample, noisy, fit, anchors, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Parametric and local tests on asymmetric XOR"
      purpose="Compare a parametric and a local test for class-conditional label noise on data that a linear model cannot fit."
      caption="Class 1 is a mixture of Gaussians at (4, 4) and (−2, −2), class 0 at (−1, 1) and (1, −1). The anchors lie on the true boundary (grey), where the posterior is 1/2. A straight logistic-regression boundary cannot follow it, so the parametric test rejects even with clean labels (set $\alpha = \beta = 0$). The local fit follows the boundary; its p-values stay larger under the null and fall as $\beta - \alpha$ grows. Very small bandwidths leave anchors with few neighbours; large ones bias the local fit towards a global one."
      controls={
        <>
          <NumberField
            label="$\alpha = P(\text{flip} \mid y = 1)$"
            value={alpha}
            onChange={(v) => set({ alpha: v })}
            min={0}
            max={0.4}
            step={0.01}
          />
          <NumberField
            label="$\beta = P(\text{flip} \mid y = 0)$"
            value={beta}
            onChange={(v) => set({ beta: v })}
            min={0}
            max={0.4}
            step={0.01}
          />
          <NumberField
            label="training points $N$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={200}
            max={2000}
            step={100}
            integer
          />
          <NumberField
            label="anchors $k$"
            value={k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={16}
            step={1}
            integer
          />
          <NumberField
            label="bandwidth $h$"
            value={h}
            onChange={(v) => set({ h: v })}
            min={0.3}
            max={2.5}
            step={0.05}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} step={1} integer />
        </>
      }
      readouts={[
        { label: 'parametric: mean fitted posterior', value: formatNumber(par.etaBar) },
        { label: 'parametric p-value', value: pValue(par.p) },
        { label: 'local: mean fitted posterior', value: formatNumber(loc.etaBar) },
        { label: 'local p-value', value: pValue(loc.p) },
        { label: 'noisy posterior at anchors, (1 − α + β)/2', value: formatNumber((1 - alpha + beta) / 2) },
      ]}
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}
