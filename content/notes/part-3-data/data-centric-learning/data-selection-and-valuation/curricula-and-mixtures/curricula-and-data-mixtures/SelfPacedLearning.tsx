import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, useParams, usePlayback, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { boundaryLine, type Rule, selfPacedStudy } from '../_shared/self-paced'

const RANGE: [number, number] = [-5, 5]

/**
 * Self-paced learning of a logistic regression on two Gaussian classes whose class-0 labels are partly flipped to 1,
 * round by round, beside the fit on every row.
 */
export function SelfPacedLearning() {
  const { values, set } = useParams({ noise: 0.3, startFraction: 0.7, growth: 1.2, rounds: 15, seed: 0 })
  const { noise, startFraction, growth, rounds, seed } = values
  const t = useTokens()

  const study = useMemo(
    () => selfPacedStudy({ seed, n: 200, noise, startFraction, growth, rounds }),
    [seed, noise, startFraction, growth, rounds],
  )
  // Step 0 is the fit on every row; step t is self-paced round t.
  const steps = useMemo(
    () => [
      {
        lambda: Number.POSITIVE_INFINITY,
        selected: study.y.map(() => true),
        rule: study.erm,
        accuracy: study.ermAccuracy,
        selectedShare: 1,
        flippedExcluded: 0,
      },
      ...study.rounds,
    ],
    [study],
  )
  const walk = usePlayback(steps.length, { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [seed, noise, startFraction, growth, rounds, pause, seek])
  const k = Math.min(walk.frame, steps.length - 1)
  const step = steps[k]
  const best = steps.reduce((b, s, i) => (s.accuracy > (steps[b]?.accuracy ?? 0) ? i : b), 0)

  const buildData = useCallback(
    (f: Figure) => {
      const ids = study.y.map((_, i) => i)
      const group = (label: number, flipped: boolean) =>
        ids.filter((i) => step.selected[i] && study.y[i] === label && study.flipped[i] === flipped)
      const out = ids.filter((i) => !step.selected[i])
      const line = (rule: Rule) => boundaryLine(rule, RANGE[0], RANGE[1])
      const ermLine = line(study.erm)
      const nowLine = line(step.rule)
      const sets = [
        { name: 'label 0', rows: group(0, false), colour: t.tab0, symbol: 'circle' },
        { name: 'label 1', rows: group(1, false), colour: t.tab1, symbol: 'circle' },
        { name: 'label 1, flipped from 0', rows: group(1, true), colour: t.tab1, symbol: 'cross' },
        { name: 'left out this round', rows: out, colour: t.muted, symbol: 'circle' },
      ].filter((s) => s.rows.length > 0)
      return cartesian(
        [
          points(
            sets.map((s) => ({
              name: s.name,
              x: s.rows.map((i) => study.x1[i] ?? 0),
              y: s.rows.map((i) => study.x2[i] ?? 0),
              colour: s.colour,
              symbol: s.symbol,
              size: s.symbol === 'cross' ? 8 : 5,
              opacity: 0.8,
            })),
          ),
          lines([
            { name: 'Bayes boundary', x: [0, 0], y: RANGE, colour: t.muted, width: 1.5, dash: 'dotted' },
            { name: 'fit on every row', x: ermLine.x, y: ermLine.y, colour: t.tab2, width: 1.5, dash: 'dashed' },
            ...(k > 0 ? [{ name: 'self-paced fit', x: nowLine.x, y: nowLine.y, colour: t.fg, width: 2.5 }] : []),
          ]),
        ],
        {
          figure: f,
          title: 'training rows and decision boundaries',
          x: { label: '$x_1$', limits: RANGE },
          y: { label: '$x_2$', limits: RANGE },
          aspect: 'equal',
        },
      )
    },
    [study, step, k, t],
  )

  const buildAccuracy = useCallback(
    (f: Figure) => {
      const xs = steps.map((_, i) => i)
      const last = steps.length - 1
      return cartesian(
        [
          lines([
            {
              name: 'Bayes accuracy',
              x: [0, last],
              y: [study.bayesAccuracy, study.bayesAccuracy],
              colour: t.muted,
              dash: 'dotted',
              width: 1.5,
            },
            {
              name: 'fit on every row',
              x: [0, last],
              y: [study.ermAccuracy, study.ermAccuracy],
              colour: t.tab2,
              dash: 'dashed',
              width: 1.5,
            },
            { name: 'test accuracy', x: xs, y: steps.map((s) => s.accuracy), colour: t.fg, width: 2 },
            { name: 'share of rows selected', x: xs, y: steps.map((s) => s.selectedShare), colour: t.tab3, width: 1.5 },
          ]),
          points([{ name: 'this round', x: [k], y: [step.accuracy], colour: t.fg, symbol: 'diamond', size: 11 }]),
        ],
        {
          figure: f,
          title: 'clean test accuracy by round',
          x: { label: 'round (0 = every row)', limits: [0, Math.max(1, last)] },
          y: { label: 'accuracy, share', limits: [0.5, 1] },
        },
      )
    },
    [steps, study, k, step, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Self-paced learning with flipped labels"
      caption={`Two Gaussian classes with means $(\\mp 1.5, 0)$ and unit covariance, 200 training rows; each class-0 label is flipped to 1 with the chosen probability. Round 0 fits an $L_2$-penalised logistic regression to every row (dashed green line); its boundary moves left of the Bayes boundary $x_1 = 0$ (grey, dotted) because the flipped rows pull it into class 0. Round 1 keeps the rows whose loss under that fit is below $\\lambda_1$, the loss quantile at the start fraction, and refits on them; each later round multiplies $\\lambda$ by the growth factor $\\mu$ and reselects under the latest fit; the current round's boundary is the ink line. Grey rows are left out; crosses mark flipped labels. Right: accuracy on 2000 clean test rows (ink, with the current round as an ink diamond), the share of rows selected (amber), the accuracy of the fit on every row (green, dashed) and the Bayes accuracy (grey, dotted). ${best > 0 ? `In this draw the accuracy rises from ${formatNumber(study.ermAccuracy)} to ${formatNumber(steps[best]?.accuracy ?? 0)} at round ${best} (Bayes ${formatNumber(study.bayesAccuracy)}) and falls back once $\\lambda$ admits the flipped rows.` : 'In this draw no round beats the fit on every row.'} Step through the rounds with the player.`}
      controls={
        <>
          <NumberField
            label="flip probability"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.45}
            step={0.05}
          />
          <NumberField
            label="start fraction"
            value={startFraction}
            onChange={(v) => set({ startFraction: v })}
            min={0.2}
            max={1}
            step={0.05}
          />
          <NumberField
            label="growth μ"
            value={growth}
            onChange={(v) => set({ growth: v })}
            min={1.05}
            max={3}
            step={0.05}
            ladder={[1.1, 1.2, 1.5, 2]}
          />
          <NumberField
            label="rounds"
            value={rounds}
            onChange={(v) => set({ rounds: v })}
            min={1}
            max={40}
            step={1}
            integer
            ladder={[5, 10, 15, 25, 40]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
          />
          <div className="w-full">
            <Player controller={walk} stamp={(i) => (i === 0 ? 'every row' : `round ${i}`)} />
          </div>
        </>
      }
      readouts={[
        { label: 'λ', value: Number.isFinite(step.lambda) ? formatNumber(step.lambda) : '∞' },
        { label: 'rows selected', value: formatNumber(step.selectedShare) },
        { label: 'flipped rows left out', value: formatNumber(step.flippedExcluded) },
        { label: 'test accuracy', value: formatNumber(step.accuracy) },
        { label: 'best round', value: `${best} (${formatNumber(steps[best]?.accuracy ?? 0)})` },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart square build={buildData} />
        <ResponsiveChart square build={buildAccuracy} />
      </div>
    </FigureFrame>
  )
}
