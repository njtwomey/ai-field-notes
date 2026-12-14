import { useCallback, useMemo } from 'react'
import { cartesian, type Curve, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  Player,
  ResponsiveChart,
  usePlayback,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { zeroRange } from '../../_shared/figure'
import { Generator } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
import { Phi, gaussPdf, grid } from '../_shared/gaussian'
import { predict, prior, update, type Belief } from '../_shared/probit'

/** Features: 0 bias, 1–3 the ad (A, B, C), 4–5 the display position (top, side). */
const ADS = ['ad A', 'ad B', 'ad C']
const TRUE_W = [-1, 0.4, 0, -0.4, 0.3, -0.3]
const AD_FREQ = [0.5, 0.4, 0.1]
const BETA = 1
const N = 800
const PRIOR_VAR = 0.5

type Impression = { active: number[]; click: boolean }

/** A seeded stream of impressions and the belief after each one. */
function simulate() {
  const r = new Generator(3)
  const stream: Impression[] = []
  const beliefs: Belief[] = [prior(TRUE_W.length, 0, PRIOR_VAR)]
  for (let n = 0; n < N; n++) {
    const u = item(r.uniform([]))
    const ad = u < AD_FREQ[0] ? 1 : u < AD_FREQ[0] + AD_FREQ[1] ? 2 : 3
    const pos = item(r.uniform([])) < 0.5 ? 4 : 5
    const active = [0, ad, pos]
    const ctr = Phi(active.reduce((s, i) => s + TRUE_W[i], 0) / BETA)
    const click = item(r.uniform([])) < ctr
    stream.push({ active, click })
    beliefs.push(update(beliefs[n], active, click ? 1 : -1, BETA))
  }
  return { stream, beliefs }
}

const { stream: STREAM, beliefs: BELIEFS } = simulate()
const W = grid(-2.5, 2.5, 201)
const STEPS = Array.from({ length: N + 1 }, (_, i) => i)
const topCtr = (b: Belief, ad: number) => predict(b, [0, ad, 4], BETA)
const TRUE_CTR = [1, 2, 3].map((ad) => Phi((TRUE_W[0] + TRUE_W[ad] + TRUE_W[4]) / BETA))
const CTR_PATHS = [1, 2, 3].map((ad) => BELIEFS.map((b) => topCtr(b, ad)))

/** Player frames. Impressions seen grow with the square of the frame, so the fast early learning plays slowly. */
const FRAMES = 241
const stepAt = (f: number) => Math.round(N * (f / (FRAMES - 1)) ** 2)
const frameAt = (step: number) => Math.round(Math.sqrt(Math.max(0, step) / N) * (FRAMES - 1))

const slot = (t: Tokens, k: number) => [t.tab0, t.tab1, t.tab2][k] ?? t.fg

/** Gaussian weight beliefs narrowing, and predicted click-through rates settling, as impressions arrive. */
export function AdPredictorStream() {
  const t = useTokens()
  const playback = usePlayback(FRAMES, { fps: 60 })
  const step = stepAt(playback.frame)
  const b = BELIEFS[step]

  const densities = useMemo(() => [1, 2, 3].map((ad) => W.map((w) => gaussPdf(w, b.mean[ad], b.variance[ad]))), [b])
  const yRange = useHeldRange(zeroRange(densities.flat()))

  const buildDensities = useCallback(
    (fig: Figure) =>
      cartesian([lines(densities.map((y, k): Curve => ({ name: ADS[k], x: W, y, colour: slot(t, k), width: 2 })))], {
        figure: fig,
        x: { label: 'ad weight', limits: [-2.5, 2.5] },
        y: { label: 'belief density', limits: yRange },
      }),
    [densities, yRange, t],
  )

  const buildPaths = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...CTR_PATHS.map((y, k): Curve => ({
              name: ADS[k],
              x: STEPS.slice(0, step + 1),
              y: y.slice(0, step + 1),
              colour: slot(t, k),
              width: 2,
            })),
            ...TRUE_CTR.map((c, k): Curve => ({
              name: `${ADS[k]} true`,
              x: [0, N],
              y: [c, c],
              colour: slot(t, k),
              width: 2,
              dash: 'dashed',
            })),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'impressions', limits: [0, N] },
          y: { label: 'predicted CTR, top position', limits: [0, 1] },
        },
      ),
    [t, step],
  )

  const seen = [1, 2, 3].map((ad) => STREAM.slice(0, step).filter((s) => s.active[1] === ad).length)
  const clicks = STREAM.slice(0, step).filter((s) => s.click).length

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Online probit regression on a stream of ad impressions"
      caption="Each impression activates a bias weight, one of three ads and one of two positions; its click is drawn from the true model. After every impression the active weights move by the update in this note. Left: the Gaussian beliefs about the three ad weights. Right: the predicted click-through rate of each ad in the top position, with the true rates dashed. Ad C is shown one time in ten, so its belief narrows slowest. The weights themselves need not approach the generating values, because adding a constant to every ad weight and subtracting it from the bias changes no prediction; the prior settles that choice. Play to watch the impressions arrive, or drag the line on the right."
      playback={playback}
      controls={
        <div className="w-full">
          <Player controller={playback} stamp={(f) => `${stepAt(f)} impressions`} />
        </div>
      }
      readouts={[
        ...ADS.map((name, k) => ({
          label: `${name}: shown ${seen[k]}, $\\sigma$`,
          value: formatNumber(Math.sqrt(b.variance[k + 1])),
        })),
        { label: 'clicks so far', value: String(clicks) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={350 / 280} build={buildDensities} />
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 280}
          narrowAspect={350 / 280}
          build={buildPaths}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={step}
              onChange={(v) => {
                playback.pause()
                playback.seek(frameAt(v))
              }}
              min={0}
              max={N}
              step={1}
              label="now"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
