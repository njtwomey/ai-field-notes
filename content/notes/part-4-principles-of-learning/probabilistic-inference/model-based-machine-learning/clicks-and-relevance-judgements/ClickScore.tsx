import { useCallback, useMemo } from 'react'
import { cartesian, type Curve, lines, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { zeroRange } from '../../_shared/figure'
import { grid } from '../_shared/gaussian'
import { CLICK_MODEL, labelProbabilities, scoreDensities } from '../_shared/clicks'

const S = grid(-1, 2, 301)

type Label = 'none' | '0' | '1' | '2'
const LABELS: { value: Label; label: string }[] = [
  { value: 'none', label: 'none' },
  { value: '0', label: '0 not relevant' },
  { value: '1', label: '1 possibly' },
  { value: '2', label: '2 relevant' },
]

/** Combine a document's click record with a judge's label and read off the relevance score and label probabilities. */
export function ClickScore() {
  const t = useTokens()
  const { values, set } = useParams({ exams: 100, rate: 0.1, label: 'none' as Label })
  const exams = values.exams
  const clicks = Math.round(values.rate * exams)
  const label = values.label
  const lab = label === 'none' ? null : Number(label)

  const d = useMemo(() => scoreDensities(S, clicks, exams, lab), [clicks, exams, lab])
  const probs = labelProbabilities(d.clicks.mean, d.clicks.variance)
  const yRange = useHeldRange(zeroRange([...d.prior, ...d.fromClicks, ...(lab !== null ? d.both : [])]))

  const build = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = [
        { name: 'prior', x: S, y: d.prior, colour: t.muted, width: 1, opacity: 0.7 },
        { name: 'clicks only', x: S, y: d.fromClicks, colour: t.tab0, width: 2 },
      ]
      if (lab !== null) curves.push({ name: 'clicks and label', x: S, y: d.both, colour: t.tab1, width: 2, area: 0.2 })
      return cartesian(
        [
          lines(curves),
          referenceLines(
            { x: CLICK_MODEL.thresholds.map((v, i) => ({ value: v, label: `threshold ${i + 1}` })) },
            { colour: t.muted, dash: 'dashed' },
          ),
        ],
        {
          figure: fig,
          x: { label: 'latent relevance score', limits: [-1, 2] },
          y: { label: 'density', limits: yRange },
        },
      )
    },
    [d, lab, yRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A relevance score from clicks and a judgement"
      caption="Set how often the document was examined and what fraction of examinations ended in a click. The click record becomes a Gaussian observation of the latent score, as sharp as the number of examinations allows; blue is the score's posterior from clicks alone, against the prior (grey). Add a judge's label to see the two sources combined (orange): a label that disagrees with many clicks barely moves the score, which flags the label for review. The dashed lines are the learned thresholds between labels 0, 1 and 2. Parameters are those Infer.NET learns on its example data."
      controls={
        <>
          <NumberField
            label="examinations"
            value={values.exams}
            onChange={(v) => set({ exams: v })}
            min={1}
            max={10000}
            integer
            log
            ladder={[1, 10, 100, 1000, 10000]}
          />
          <NumberField
            label="click rate"
            value={values.rate}
            onChange={(v) => set({ rate: v })}
            min={0}
            max={1}
            step={0.01}
            format={(v) => v.toFixed(2)}
          />
          <Select label="judge's label" value={values.label} options={LABELS} onChange={(v) => set({ label: v })} />
        </>
      }
      readouts={[
        { label: 'clicks / exams', value: `${clicks} / ${exams}` },
        {
          label: 'score from clicks',
          value: `${formatNumber(d.clicks.mean)} ± ${formatNumber(Math.sqrt(d.clicks.variance))}`,
        },
        ...(lab !== null ? [{ label: 'with label', value: `${formatNumber(d.mean)} ± ${formatNumber(d.sd)}` }] : []),
        { label: 'P(label 0, 1, 2 | clicks)', value: probs.map((p) => formatNumber(p)).join(', ') },
      ]}
    >
      <ResponsiveChart aspect={720 / 280} build={build} />
    </FigureFrame>
  )
}
