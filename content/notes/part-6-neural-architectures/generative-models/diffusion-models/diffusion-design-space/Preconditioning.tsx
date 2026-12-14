import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { edmPreconditioning } from 'omai-engine/stochastic'

const LOG_MIN = Math.log10(0.002)
const LOG_MAX = Math.log10(80)
const GRID = Array.from({ length: 241 }, (_, i) => LOG_MIN + ((LOG_MAX - LOG_MIN) * i) / 240)
const f3 = (v: number) => formatNumber(Number(v.toPrecision(3)))

/**
 * EDM's preconditioning against the noise level σ (Karras et al., 2022): the denoiser is
 * D(x; σ) = c_skip x + c_out F(c_in x; c_noise), with every coefficient from the engine's `edmPreconditioning`. The
 * fourth curve is how much a unit error in the network's output moves the clean-data estimate: σ for a noise
 * predictor, 1 for a direct clean-data predictor, and c_out for EDM's F.
 */
export function Preconditioning() {
  const t = useTokens()
  const { values, set } = useParams({ logSigma: 0, sigmaData: 0.5 })
  const sigma = 10 ** values.logSigma

  const curves = useMemo(() => {
    const at = GRID.map((g) => edmPreconditioning(10 ** g, values.sigmaData))
    return {
      cSkip: at.map((c) => c.cSkip),
      cOut: at.map((c) => c.cOut),
      cIn: at.map((c) => c.cIn),
      epsilon: GRID.map((g) => 10 ** g),
    }
  }, [values.sigmaData])
  const now = edmPreconditioning(sigma, values.sigmaData)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: '$c_{\\mathrm{skip}}$', x: GRID, y: curves.cSkip, colour: t.tab0 },
            {
              name: '$c_{\\mathrm{out}}$ = $\\hat{x}_0$ error per unit error of $F$',
              x: GRID,
              y: curves.cOut,
              colour: t.tab1,
            },
            { name: '$c_{\\mathrm{in}}$', x: GRID, y: curves.cIn, colour: t.tab2 },
            {
              name: '$\\hat{x}_0$ error per unit error of $\\hat{\\varepsilon}$ ($= \\sigma$)',
              x: GRID,
              y: curves.epsilon,
              colour: t.muted,
              dash: 'dashed',
            },
          ]),
          points([
            {
              name: 'at $\\sigma$',
              x: [values.logSigma, values.logSigma, values.logSigma],
              y: [now.cSkip, now.cOut, now.cIn],
              colour: t.fg,
              symbol: 'diamond',
              size: 8,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: '$\\log_{10} \\sigma$', limits: [LOG_MIN, LOG_MAX] },
          y: { label: 'coefficient', scale: 'log', limits: [1e-5, 100] },
        },
      ),
    [curves, now, values.logSigma, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="EDM preconditioning across noise levels"
      caption="The denoiser $D(x; \sigma) = c_{\mathrm{skip}} x + c_{\mathrm{out}} F(c_{\mathrm{in}} x; c_{\mathrm{noise}})$ as Karras et al. define it, with $\sigma_{\mathrm{data}}$ the data's standard deviation. At small $\sigma$, $c_{\mathrm{skip}} \approx 1$ and $c_{\mathrm{out}} \approx \sigma$: the noisy input is already nearly clean, and the network only supplies a small correction whose errors are scaled down by $\sigma$. At large $\sigma$, $c_{\mathrm{skip}} \approx 0$ and $c_{\mathrm{out}} \approx \sigma_{\mathrm{data}}$: the network predicts the clean data itself, and its errors are not amplified, whereas a noise predictor's errors would be multiplied by $\sigma$ (dashed). $c_{\mathrm{in}}$ keeps the network's input at unit variance. Drag the vertical line to read the coefficients at one $\sigma$."
      controls={
        <>
          <NumberField
            label="$\log_{10} \sigma$"
            value={values.logSigma}
            onChange={(v) => set({ logSigma: v })}
            min={Number(LOG_MIN.toFixed(2))}
            max={Number(LOG_MAX.toFixed(2))}
            step={0.05}
          />
          <NumberField
            label="$\sigma_{\mathrm{data}}$"
            value={values.sigmaData}
            onChange={(v) => set({ sigmaData: v })}
            min={0.1}
            max={2}
            step={0.05}
          />
        </>
      }
      readouts={[
        { label: '$\\sigma$', value: f3(sigma) },
        { label: '$c_{\\mathrm{skip}}$', value: f3(now.cSkip) },
        { label: '$c_{\\mathrm{out}}$', value: f3(now.cOut) },
        { label: '$c_{\\mathrm{in}}$', value: f3(now.cIn) },
        { label: '$c_{\\mathrm{noise}} = \\ln(\\sigma)/4$', value: f3(now.cNoise) },
        { label: 'loss weight $1/c_{\\mathrm{out}}^2$', value: f3(1 / now.cOut ** 2) },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 280}
        narrowAspect={1.3}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab3}
            axis="x"
            value={values.logSigma}
            onChange={(v) => set({ logSigma: Math.round(v * 20) / 20 })}
            min={LOG_MIN}
            max={LOG_MAX}
            step={0.05}
            label="$\log_{10} \sigma$"
          />
        }
      />
    </FigureFrame>
  )
}
