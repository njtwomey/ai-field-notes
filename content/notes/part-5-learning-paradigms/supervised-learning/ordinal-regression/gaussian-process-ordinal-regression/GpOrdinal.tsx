import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { MathText } from '@/components/content/MathText'
import { useClassColors } from '../_shared/classColor'
import { fitGpOrdinal, gpOrdinalData } from '../_shared/laplace'
import { linspace, toFlat } from 'omai-engine/tensor'

const XS = toFlat(linspace(-3.2, 3.2, 129))
const DATA = gpOrdinalData()
const GAP = 0.1

/**
 * Gaussian-process ordinal regression on 30 points with four classes, fitted by the Laplace approximation. The
 * thresholds on the latent axis are draggable; the readout shows how the approximate evidence responds.
 */
export function GpOrdinal() {
  const t = useTokens()
  const { values: state, set } = useParams({ lengthscale: 1, sigma: 0.3 })
  const [b, setB] = useState([-1, 0, 1])

  const setThreshold = (j: number) => (v: number) =>
    setB((th) => {
      const lo = j > 0 ? th[j - 1] + GAP : -3.5
      const hi = j < th.length - 1 ? th[j + 1] - GAP : 3.5
      const next = th.slice()
      next[j] = Math.round(Math.min(hi, Math.max(lo, v)) * 100) / 100
      return next
    })

  const colors = useClassColors(4)
  const [b0, b1, b2] = b
  const result = useMemo(() => {
    const fit = fitGpOrdinal(DATA.x, DATA.y, [b0, b1, b2], state.lengthscale, state.sigma)
    const latent = XS.map(fit.latent)
    const sd = latent.map((l) => 2 * Math.sqrt(l.variance))
    const latentCurves = {
      mean: latent.map((l) => l.mean),
      upper: latent.map((l, i) => l.mean + sd[i]),
      lower: latent.map((l, i) => l.mean - sd[i]),
    }
    // The mode at each training point, one set per observed class so each takes its class colour.
    const modes = [0, 1, 2, 3].map((k) => {
      const idx = DATA.y.flatMap((y, i) => (y === k ? [i] : []))
      return { k, x: idx.map((i) => DATA.x[i]), y: idx.map((i) => fit.mode[i]) }
    })
    const probs = XS.map(fit.probs)
    const probCurves = [0, 1, 2, 3].map((k) => probs.map((p) => p[k]))
    const correct = DATA.x.filter((v, i) => {
      const p = fit.probs(v)
      return p.indexOf(Math.max(...p)) === DATA.y[i]
    }).length
    return { latentCurves, modes, probCurves, evidence: fit.logEvidence, accuracy: correct / DATA.x.length }
  }, [b0, b1, b2, state.lengthscale, state.sigma])

  const buildLatent = useCallback(
    (fig: Figure) => {
      const sets: PointSet[] = result.modes
        .filter((m) => m.x.length > 0)
        .map((m) => ({ name: 'mode at a training point', x: m.x, y: m.y, colour: colors[m.k] }))
      return cartesian(
        [
          lines([
            { name: 'posterior mean of $f$', x: XS, y: result.latentCurves.mean, colour: t.fg },
            {
              name: '$+2$ sd',
              x: XS,
              y: result.latentCurves.upper,
              colour: t.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
            {
              name: '$-2$ sd',
              x: XS,
              y: result.latentCurves.lower,
              colour: t.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
          ]),
          ...(sets.length ? [points(sets)] : []),
        ],
        {
          figure: fig,
          x: { label: 'input $x$', limits: [-3.2, 3.2] },
          y: { label: 'latent $f$', limits: [-3.5, 3.5] },
        },
      )
    },
    [result, colors, t],
  )
  const buildProbs = useCallback(
    (fig: Figure) =>
      cartesian(
        [lines(result.probCurves.map((y, k) => ({ name: `$P(y = ${k + 1} \\mid x)$`, x: XS, y, colour: colors[k] })))],
        {
          figure: fig,
          x: { label: 'input $x$', limits: [-3.2, 3.2] },
          y: { label: 'class probability', limits: [0, 1] },
        },
      ),
    [result, colors],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Gaussian-process ordinal regression"
      caption={
        <MathText text="Top: the posterior over the latent function $f$ under a squared-exponential kernel (ink mean, dashed grey $\pm 2$ standard deviations), with the thresholds $b_1 < b_2 < b_3$ as horizontal lines. Markers show the posterior mode $\hat f(x_i)$ at each training input, coloured by its observed class; a good fit places each marker between its class's thresholds. Bottom: the predictive class probabilities, which widen where the latent posterior is uncertain. Drag a threshold to move it and watch the approximate log evidence, which is the quantity Chu and Ghahramani maximise to set the thresholds, the lengthscale and the noise." />
      }
      controls={
        <>
          <NumberField
            label="lengthscale $\ell$"
            value={state.lengthscale}
            onChange={(v) => set({ lengthscale: v })}
            min={0.2}
            max={3}
            step={0.05}
          />
          <NumberField
            label="noise $\sigma$"
            value={state.sigma}
            onChange={(v) => set({ sigma: v })}
            min={0.05}
            max={1}
            step={0.01}
          />
        </>
      }
      readouts={[
        { label: 'log evidence (Laplace)', value: formatNumber(result.evidence) },
        { label: 'training accuracy', value: formatNumber(result.accuracy) },
        { label: 'thresholds', value: b.map((v) => formatNumber(v)).join(', ') },
      ]}
    >
      <div className="flex flex-col gap-2">
        <div role="img" aria-label="Latent posterior with draggable thresholds">
          <ResponsiveChart
            aspect={720 / 280}
            narrowAspect={1.4}
            build={buildLatent}
            overlay={
              <>
                {b.map((v, j) => (
                  <DraggableLine
                    colour={t.tab0}
                    key={j}
                    axis="y"
                    value={v}
                    onChange={setThreshold(j)}
                    min={-3.5}
                    max={3.5}
                    label={`b${j + 1}`}
                  />
                ))}
              </>
            }
          />
        </div>
        <div role="img" aria-label="Predictive class probabilities">
          <ResponsiveChart aspect={720 / 220} narrowAspect={1.8} build={buildProbs} />
        </div>
      </div>
    </FigureFrame>
  )
}
