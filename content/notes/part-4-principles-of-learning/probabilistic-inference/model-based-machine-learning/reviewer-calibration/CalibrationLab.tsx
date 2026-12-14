import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, padRange, type Range } from 'omai-render/figure'
import {
  alongAxis,
  chain,
  DraggablePoints,
  FigureFrame,
  inBox,
  ResponsiveChart,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item } from 'omai-engine/tensor'
import { Button } from '@/components/ui/button'
import { calibrate, makeConference, scoreReviews, spearman, topK } from '../_shared/reviewers'

const MU = 5
const NOISE_SD = 0.5
const PRIOR = { mu: MU, qualityVar: 1, biasVar: 1, noiseVar: NOISE_SD ** 2 }
/** A standard normal draw function on its own seeded stream. */
const normalDraws = (seed: number) => {
  const g = new Generator(keyFromPath(0, seed))
  return () => item(g.normal([]))
}
const CONF = makeConference(normalDraws(2), NOISE_SD)
const START = [-1.5, -1, -0.5, 0.5, 1, 1.5]
const REVIEWERS = START.map((_, r) => r + 1)
const ACCEPT = 4
const round = (v: number) => Math.round(v * 20) / 20
const TRUTH = CONF.quality.map((q) => MU + q)
const BEST = topK(TRUTH, ACCEPT)
const hits = (xs: number[]) => [...topK(xs, ACCEPT)].filter((i) => BEST.has(i)).length

const LO = Math.min(...TRUTH) - 0.5
const HI = Math.max(...TRUTH) + 0.5

/** Drag each reviewer's bias; compare raw mean scores with calibrated qualities against the truth. */
export function CalibrationLab() {
  const t = useTokens()
  const [bias, setBias] = useState(START)

  const { raw, cal } = useMemo(() => {
    const reviews = scoreReviews(CONF, bias, MU)
    const raw = CONF.quality.map((_, p) => {
      const s = reviews.filter((r) => r.paper === p)
      return s.reduce((a, r) => a + r.score, 0) / s.length
    })
    return { raw, cal: calibrate(reviews, CONF.quality.length, bias.length, PRIOR) }
  }, [bias])

  const xRange = useHeldRange(padRange([LO, HI], 0.04))
  const yFit: Range = padRange(extentOf([LO, HI, ...raw, ...cal.quality]) ?? [LO, HI], 0.04)
  const yRange = useHeldRange(yFit)

  const buildBias = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([
            // The larger diamonds first, so a true bias that the model recovers shows as a dot inside its diamond.
            { name: 'inferred bias', x: REVIEWERS, y: cal.bias, colour: t.fg, symbol: 'diamond', size: 12 },
            { name: 'true bias', x: REVIEWERS, y: bias, colour: t.tab0 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'reviewer', limits: [0.5, 6.5], ticks: { interval: 1 } },
          y: { label: 'bias (score points)', limits: [-2.5, 2.5] },
        },
      ),
    [bias, cal, t],
  )

  const buildPapers = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'perfect', x: [LO, HI], y: [LO, HI], colour: t.muted, width: 1, opacity: 0.7 }]),
          points([
            { name: 'raw mean score', x: TRUTH, y: raw, colour: t.tab1 },
            { name: 'calibrated quality', x: TRUTH, y: cal.quality, colour: t.tab2 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'true quality', limits: xRange },
          y: { label: 'estimate', limits: yRange },
        },
      ),
    [raw, cal, xRange, yRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Raw and calibrated paper scores"
      caption="Twelve papers, six reviewers, three reviews per paper. Reviewers 1 to 3 mostly review the six best papers and reviewers 4 to 6 the six worst, as happens when reviewers are matched to sub-areas. Left: drag each reviewer's bias (blue), the amount they add to every score; the ink diamonds are the biases the model infers. Right: each paper's raw mean score (orange) and its calibrated quality (posterior mean, green) against the true quality, with the grey diagonal marking a perfect estimate. With harsh reviewers on strong papers and lenient ones on weak papers, raw means squeeze the field together and scramble the ranking; the calibrated estimates undo it."
      controls={
        <Button variant="outline" size="sm" onClick={() => setBias(START)}>
          reset biases
        </Button>
      }
      readouts={[
        { label: 'rank correlation, raw', value: formatNumber(spearman(raw, TRUTH)) },
        { label: 'rank correlation, calibrated', value: formatNumber(spearman(cal.quality, TRUTH)) },
        { label: `true top ${ACCEPT} found, raw`, value: String(hits(raw)) },
        { label: `true top ${ACCEPT} found, calibrated`, value: String(hits(cal.quality)) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 300}
          narrowAspect={350 / 300}
          build={buildBias}
          overlay={
            <DraggablePoints
              points={bias.map((b, r) => [r + 1, b] as const)}
              constrainEach={(r) => chain(alongAxis('y', r + 1), inBox([0.5, 6.5], [-2.5, 2.5]))}
              onChange={(pts) => setBias((old) => old.map((v, j) => (pts[j] ? round(pts[j][1]) : v)))}
              // Transparent: the true-bias dots and the diamonds are drawn by the chart and show through the handles.
              colour="transparent"
              radius={9}
              labels={bias.map((_, r) => `reviewer ${r + 1}`)}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 300} narrowAspect={350 / 300} build={buildPapers} />
      </div>
    </FigureFrame>
  )
}
