import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Phi, grid } from '../_shared/gaussian'

const S = grid(-10, 10, 201)

/** Why the classifier adds noise before the threshold: the step becomes a probit curve whose width is the noise. */
export function NoisyThreshold() {
  const t = useTokens()
  const { values, set } = useParams({ threshold: 2, noiseVar: 10, weightVar: 0 })

  const curves = useMemo(() => {
    const sd = Math.sqrt(values.noiseVar)
    const sdAll = Math.sqrt(values.noiseVar + values.weightVar)
    return {
      step: S.map((s) => (s > values.threshold ? 1 : 0)),
      noisy: S.map((s) => Phi((s - values.threshold) / sd)),
      uncertain: S.map((s) => Phi((s - values.threshold) / sdAll)),
    }
  }, [values.threshold, values.noiseVar, values.weightVar])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'no noise (step)', x: S, y: curves.step, colour: t.muted, width: 1, opacity: 0.7 },
            { name: 'noisy score', x: S, y: curves.noisy, colour: t.tab0, width: 2 },
            {
              name: 'noisy score, uncertain weights',
              x: S,
              y: curves.uncertain,
              colour: t.tab1,
              width: 2,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'score', limits: [-10, 10] },
          // A margin past 0 and 1, so the step's flat parts are not hidden under the plot's borders.
          y: { label: 'P(reply)', limits: [-0.04, 1.04] },
        },
      ),
    [curves, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="From a hard threshold to a reply probability"
      caption="The reply probability as a function of an email's score. Without noise (grey step), the model says reply exactly when the score passes the threshold, and one mislabelled email has probability zero. Gaussian noise of variance $\sigma^2$ turns the step into $\Phi((\text{score} - \theta)/\sigma)$ (blue). Uncertainty about the weights adds its variance to $\sigma^2$ and flattens the curve further (orange, dashed), so an unfamiliar email gets a less extreme prediction. Drag the threshold line."
      controls={
        <>
          <NumberField
            label="threshold $\theta$"
            value={values.threshold}
            onChange={(v) => set({ threshold: v })}
            min={-6}
            max={6}
            step={0.1}
            format={(v) => v.toFixed(1)}
          />
          <NumberField
            label="noise variance $\sigma^2$"
            value={values.noiseVar}
            onChange={(v) => set({ noiseVar: v })}
            min={0.1}
            max={30}
            step={0.1}
            format={(v) => v.toFixed(1)}
          />
          <NumberField
            label="score variance from the weights"
            value={values.weightVar}
            onChange={(v) => set({ weightVar: v })}
            min={0}
            max={10}
            step={0.1}
            format={(v) => v.toFixed(1)}
          />
        </>
      }
      readouts={[
        { label: 'P(reply | score 0)', value: formatNumber(Phi(-values.threshold / Math.sqrt(values.noiseVar))) },
        { label: 'P(reply | score 5)', value: formatNumber(Phi((5 - values.threshold) / Math.sqrt(values.noiseVar))) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab2}
            axis="x"
            value={values.threshold}
            onChange={(v) => set({ threshold: v })}
            min={-6}
            max={6}
            step={0.1}
            label="threshold"
          />
        }
      />
    </FigureFrame>
  )
}
