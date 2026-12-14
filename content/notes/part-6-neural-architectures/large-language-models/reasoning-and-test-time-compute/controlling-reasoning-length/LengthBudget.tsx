import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { lengthStudy } from '../_shared/reasoning-length'

/** Log-scale spread of the thinking length a problem needs, in both classes. */
const SPREAD = 0.75
const CAP_MIN = 128
const CAP_MAX = 32768
/** Eight caps per doubling, from 128 to 32,768 tokens. */
const CAPS = Array.from({ length: 65 }, (_, i) => 2 ** (7 + i / 8))

const tokens = (v: number) => `${formatNumber(Math.round(v), { digits: 5 })} tokens`

/** Accuracy against a thinking-token cap for easy, hard and mixed problems, and accuracy against tokens spent. */
export function LengthBudget() {
  const t = useTokens()
  const { values, set } = useParams({
    cap: 2048,
    hardShare: 0.5,
    easyMedian: 500,
    hardMedian: 4000,
    verbose: 2.5,
    concise: 1.2,
  })
  const cap = Math.min(CAP_MAX, Math.max(CAP_MIN, values.cap))
  const { hardShare, easyMedian, hardMedian, verbose, concise } = values

  const study = useMemo(
    () =>
      lengthStudy({
        caps: CAPS,
        easy: { median: easyMedian, spread: SPREAD },
        hard: { median: hardMedian, spread: SPREAD },
        hardShare,
        verbose,
        concise,
      }),
    [easyMedian, hardMedian, hardShare, verbose, concise],
  )
  const at = useMemo(
    () =>
      lengthStudy({
        caps: [cap],
        easy: { median: easyMedian, spread: SPREAD },
        hard: { median: hardMedian, spread: SPREAD },
        hardShare,
        verbose,
        concise,
      }),
    [cap, easyMedian, hardMedian, hardShare, verbose, concise],
  )
  const one = (series: readonly number[]) => series[0] ?? 0

  const buildCap = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'easy problems', x: CAPS, y: study.easyAccuracy, colour: t.tab0, width: 2 },
            { name: 'hard problems', x: CAPS, y: study.hardAccuracy, colour: t.tab1, width: 2 },
            { name: 'the mix', x: CAPS, y: study.mixAccuracy, colour: t.tab2, width: 2.5 },
          ]),
          points([
            {
              name: 'at the cap',
              x: [cap, cap, cap],
              y: [one(at.easyAccuracy), one(at.hardAccuracy), one(at.mixAccuracy)],
              colour: t.fg,
              symbol: 'diamond',
              size: 8,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'accuracy under a thinking cap',
          x: { label: 'thinking-token cap B (log scale)', scale: 'log', limits: [CAP_MIN, CAP_MAX] },
          y: { label: 'accuracy', limits: [0, 1] },
        },
      ),
    [study, at, cap, t],
  )

  const buildCost = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: `capped, trained for accuracy ($\\kappa$ = ${formatNumber(verbose, { digits: 2 })})`,
              x: study.verboseTokens,
              y: study.mixAccuracy,
              colour: t.tab3,
              width: 2,
            },
            {
              name: `capped, trained with a length penalty ($\\kappa$ = ${formatNumber(concise, { digits: 2 })})`,
              x: study.conciseTokens,
              y: study.mixAccuracy,
              colour: t.tab4,
              width: 2,
            },
          ]),
          points([
            {
              name: 'at the cap',
              x: [one(at.verboseTokens), one(at.conciseTokens)],
              y: [one(at.mixAccuracy), one(at.mixAccuracy)],
              colour: t.fg,
              symbol: 'diamond',
              size: 8,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'accuracy against tokens spent (the mix)',
          x: { label: 'mean thinking tokens per problem (log scale)', scale: 'log', limits: [CAP_MIN, CAP_MAX] },
          y: { label: 'accuracy', limits: [0, 1] },
        },
      ),
    [study, at, verbose, concise, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Accuracy and cost under a thinking-token cap"
      caption={`A simple model of a reasoning model. Each problem needs $R$ thinking tokens before the model has its answer; $\\ln R$ is normal with spread ${SPREAD} around the log of its class median. A trace that reaches $R$ is right with probability 0.9; a trace cut off by the cap $B$ before $R$ ends in a guess, right with probability 0.1. After it has the answer the model keeps checking until $\\kappa R$, so a cap between $R$ and $\\kappa R$ saves tokens at no cost in accuracy. Left: accuracy against the cap for easy problems, hard problems and their mix. Right: the mix's accuracy against the mean tokens it spends, for the model trained for accuracy alone and for the same model after a length penalty shrank its overthinking factor $\\kappa$. Drag the vertical line, or type a cap, to move the diamonds.`}
      controls={
        <>
          <NumberField
            label="cap $B$ (tokens)"
            value={cap}
            onChange={(v) => set({ cap: v })}
            min={CAP_MIN}
            max={CAP_MAX}
            step={1}
            integer
            ladder={[512, 2048, 8192, 32768]}
          />
          <NumberField
            label="share of hard problems"
            value={hardShare}
            onChange={(v) => set({ hardShare: Math.min(1, Math.max(0, v)) })}
            min={0}
            max={1}
            step={0.05}
          />
          <NumberField
            label="easy median need"
            value={easyMedian}
            onChange={(v) => set({ easyMedian: Math.min(8000, Math.max(50, v)) })}
            min={50}
            max={8000}
            step={50}
            integer
            ladder={[250, 500, 1000]}
          />
          <NumberField
            label="hard median need"
            value={hardMedian}
            onChange={(v) => set({ hardMedian: Math.min(32000, Math.max(200, v)) })}
            min={200}
            max={32000}
            step={100}
            integer
            ladder={[2000, 4000, 8000, 16000]}
          />
          <NumberField
            label="overthinking factor $\kappa$, accuracy-only"
            value={verbose}
            onChange={(v) => set({ verbose: Math.min(6, Math.max(1, v)) })}
            min={1}
            max={6}
            step={0.1}
          />
          <NumberField
            label="overthinking factor $\kappa$, length-penalised"
            value={concise}
            onChange={(v) => set({ concise: Math.min(6, Math.max(1, v)) })}
            min={1}
            max={6}
            step={0.1}
          />
        </>
      }
      readouts={[
        { label: 'accuracy, easy', value: formatNumber(one(at.easyAccuracy), { digits: 3 }) },
        { label: 'accuracy, hard', value: formatNumber(one(at.hardAccuracy), { digits: 3 }) },
        { label: 'accuracy, mix', value: formatNumber(one(at.mixAccuracy), { digits: 3 }) },
        { label: 'tokens, accuracy-only', value: tokens(one(at.verboseTokens)) },
        { label: 'tokens, length-penalised', value: tokens(one(at.conciseTokens)) },
        { label: 'traces cut (accuracy-only)', value: formatNumber(one(at.verboseCut), { digits: 2 }) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={1.15}
          build={buildCap}
          overlay={
            <DraggableLine
              colour={t.tab5}
              axis="x"
              value={cap}
              onChange={(v) => set({ cap: v })}
              min={CAP_MIN}
              max={CAP_MAX}
              step={1}
              label="cap $B$"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={1.15} build={buildCost} />
      </div>
    </FigureFrame>
  )
}
