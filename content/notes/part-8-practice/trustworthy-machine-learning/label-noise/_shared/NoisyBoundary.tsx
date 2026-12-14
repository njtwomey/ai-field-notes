import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { boundaryLine, corrupt, fitLogistic, lineAnchors, parametricTest, twoGaussians } from './noiseTests'

const XS = [-4.5, 4.5]
const SHOWN = 400
const CLEAN = XS.map((x) => -x)
const LABEL_NAMES = ['noisy label 0', 'noisy label 1']
const logit = (p: number) => Math.log(p / (1 - p))

/**
 * Two unit-variance Gaussians at (1, 1) and (−1, −1), labels flipped with rates α (positives) and β (negatives),
 * logistic regression fitted to the noisy labels. With `withTest`, anchors on the true boundary (posterior 1/2) and
 * the z-test of Poyiadzi et al. (2022) for H₀: α = β.
 */
export function NoisyBoundary({ withTest = false }: { withTest?: boolean }) {
  const t = useTokens()
  const { values, set } = useParams({ alpha: 0, beta: 0.15, tied: false as boolean, n: 1000, k: 8, seed: 1 })
  const { alpha, beta, tied, n, k, seed } = values
  const b = tied ? alpha : beta

  const sample = useMemo(() => twoGaussians(n, seed), [n, seed])
  const noisy = useMemo(() => corrupt(sample, alpha, b), [sample, alpha, b])
  const fit = useMemo(() => fitLogistic(sample.X, noisy), [sample, noisy])
  const anchors = useMemo(() => lineAnchors(k, seed + 7), [k, seed])
  const test = useMemo(() => parametricTest(fit, anchors), [fit, anchors])

  // Clean posterior: logit η = 2(x₁ + x₂). The noisy Bayes rule thresholds η̃ at 1/2, i.e. η at (1/2 − β)/(1 − α − β).
  const etaStar = (0.5 - b) / (1 - alpha - b)
  const noisyBayes = logit(Math.min(Math.max(etaStar, 1e-6), 1 - 1e-6)) / 2

  const shown = useMemo(() => {
    const X = sample.X.slice(0, SHOWN)
    return { x: X.map((p) => p[0]), y: X.map((p) => p[1]), group: noisy.slice(0, SHOWN) }
  }, [sample, noisy])
  const noisyLine = useMemo(() => XS.map((x) => noisyBayes - x), [noisyBayes])
  const fitted = useMemo(() => boundaryLine(fit.theta, XS), [fit])
  const anchorXY = useMemo(() => ({ x: anchors.map((a) => a[0]), y: anchors.map((a) => a[1]) }), [anchors])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points(
            [0, 1].map((c) => ({
              name: LABEL_NAMES[c],
              x: shown.x.filter((_, i) => shown.group[i] === c),
              y: shown.y.filter((_, i) => shown.group[i] === c),
              colour: c === 1 ? t.tab1 : t.tab0,
              size: 5,
            })),
          ),
          lines([
            { name: 'clean Bayes boundary', x: XS, y: CLEAN, dash: 'dashed', colour: t.muted },
            { name: 'noisy Bayes boundary', x: XS, y: noisyLine, dash: 'dashed', colour: t.tab2 },
            { name: 'fitted to noisy labels', x: XS, y: fitted, colour: t.fg },
          ]),
          ...(withTest ? [points([{ name: 'anchors', ...anchorXY, colour: t.fg, size: 9, outline: true }])] : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-4.5, 4.5] },
          y: { label: '$x_2$', limits: [-4.5, 4.5] },
        },
      ),
    [shown, noisyLine, fitted, anchorXY, withTest, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title={withTest ? 'Testing for class-conditional noise at anchors' : 'Where the noisy decision boundary goes'}
      purpose="Change the label-flip rates and see how the noisy Bayes boundary and a fitted logistic regression move away from the clean boundary."
      caption={
        withTest
          ? 'Logistic regression (ink line) is fitted to labels flipped with rates $\\alpha$ (positives) and $\\beta$ (negatives). The anchors (ink circles) lie on the clean boundary, where the true posterior is 1/2. Under uniform noise ($\\alpha = \\beta$) the fitted posterior there stays near 1/2; under class-conditional noise it moves towards $(1 - \\alpha + \\beta)/2$ (further, in this example, because the logistic model is misspecified under noise), and the $z$-score grows with the number of points, the number of anchors and $|\\alpha - \\beta|$. Tie $\\beta$ to $\\alpha$ to see the null hold.'
          : 'Labels are flipped with rate $\\alpha$ for positives and $\\beta$ for negatives. Under uniform noise (tie $\\beta$ to $\\alpha$) the noisy Bayes boundary (dashed green), where the noisy posterior is 1/2, stays on the clean one (dashed grey) and so does the fitted logistic regression (ink). Under class-conditional noise both move into the region of the class whose labels are flipped more. The fitted line moves further than the noisy Bayes boundary, because the noisy posterior is no longer a logistic function of a linear score and the model is misspecified.'
      }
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
          {/* Hidden while β is tied to α: the readouts and the boundaries then use α for both. */}
          {!tied && (
            <NumberField
              label="$\beta = P(\text{flip} \mid y = 0)$"
              value={beta}
              onChange={(v) => set({ beta: v })}
              min={0}
              max={0.4}
              step={0.01}
            />
          )}
          <Toggle label="uniform noise ($\beta = \alpha$)" value={tied} onChange={(v) => set({ tied: v })} />
          <NumberField
            label="training points $N$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={200}
            max={5000}
            step={100}
            integer
          />
          {withTest && (
            <NumberField
              label="anchors $k$"
              value={k}
              onChange={(v) => set({ k: v })}
              min={1}
              max={32}
              step={1}
              integer
            />
          )}
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={0} step={1} integer />
        </>
      }
      readouts={
        withTest
          ? [
              { label: 'mean fitted posterior at anchors', value: formatNumber(test.etaBar) },
              { label: 'noisy posterior there, (1 − α + β)/2', value: formatNumber((1 - alpha + b) / 2) },
              { label: 'standard error under H₀', value: formatNumber(test.se) },
              { label: 'z', value: formatNumber(test.z) },
              { label: 'two-sided p-value', value: test.p < 1e-4 ? '< 0.0001' : formatNumber(test.p) },
            ]
          : [
              { label: 'clean η on the noisy Bayes boundary', value: formatNumber(etaStar) },
              { label: 'noisy Bayes boundary crosses x₁ = x₂ at', value: formatNumber(noisyBayes / 2) },
              {
                label: 'fitted boundary crosses x₁ = x₂ at',
                value: formatNumber(-fit.theta[0] / (fit.theta[1] + fit.theta[2])),
              },
            ]
      }
    >
      <div className="mx-auto w-full max-w-xl">
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}
