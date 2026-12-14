import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, columns } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { optimismCurve, templateStudy } from '../_shared/template-selection'

/** Numbers of templates for the curve. */
const COUNTS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30]
const MAX_TEMPLATES = 30

/**
 * Scoring prompt templates on a development set and keeping the best: one draw of development scores against the true
 * accuracies, and the expected score of the chosen template against its expected true accuracy as templates are added.
 */
export function TemplateSelection() {
  const t = useTokens()
  const { values, set } = useParams({ templates: 10, examples: 50, base: 0.7, spread: 0.1, seed: 1 })
  const { templates, examples, base, spread, seed } = values

  const study = useMemo(
    () => templateStudy(templates, examples, base, spread, seed),
    [templates, examples, base, spread, seed],
  )
  const curve = useMemo(() => optimismCurve(COUNTS, examples, base, spread, seed), [examples, base, spread, seed])

  const ids = useMemo(() => study.truth.map((_, i) => i + 1), [study])
  const buildDraw = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          columns([
            {
              x: ids,
              height: [...study.dev],
              width: 0.7,
              name: 'development accuracy (one draw)',
              colour: t.tab0,
              opacity: 1,
            },
          ]),
          lines([{ name: 'true accuracy', x: ids, y: [...study.truth], colour: t.fg, width: 2, markers: true }]),
          points([
            {
              name: 'chosen template',
              x: [study.chosen + 1],
              y: [study.dev[study.chosen] ?? 0],
              colour: t.fg,
              symbol: 'diamond' as const,
              size: 12,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'templates scored on the development set',
          x: {
            label: 'template (by true accuracy)',
            limits: [0.5, ids.length + 0.5],
            ticks: { interval: ids.length > 15 ? 2 : 1 },
          },
          y: { label: 'accuracy', limits: [Math.max(0, base - spread - 0.25), Math.min(1, base + spread + 0.25)] },
        },
      ),
    [ids, study, base, spread, t],
  )

  const buildCurve = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'development score of the chosen template',
              x: COUNTS,
              y: curve.dev,
              colour: t.tab0,
              width: 2,
              markers: true,
            },
            { name: 'its true accuracy', x: COUNTS, y: curve.truth, colour: t.tab1, width: 2, markers: true },
            { name: 'best true accuracy', x: COUNTS, y: curve.best, colour: t.muted, dash: 'dashed' },
          ]),
        ],
        {
          figure: fig,
          title: 'averaged over 400 draws',
          x: { label: 'number of templates tried', limits: [0, MAX_TEMPLATES + 1] },
          y: { label: 'accuracy', limits: [Math.max(0, base - spread - 0.1), Math.min(1, base + spread + 0.2)] },
        },
      ),
    [curve, base, spread, t],
  )

  const bestTrue = Math.max(...study.truth)
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Choosing a prompt template by its development score"
      caption="Each template has a true accuracy (ink line), spread evenly over a band. Scoring every template on the same number of development examples gives noisy accuracies (bars), and the template with the highest score is kept (diamond). Its score is the largest of several noisy numbers, so it is biased upwards: on average it overstates the chosen template's true accuracy, and the chosen template is often not the best one. Right: averages over 400 draws as more templates are tried. Drag the vertical line to set the number of templates. The gap between the two coloured curves is what a report of the best development score overstates; a fresh test set removes it."
      controls={
        <>
          <NumberField
            label="development examples"
            value={examples}
            onChange={(v) => set({ examples: Math.min(5000, Math.max(5, Math.round(v))) })}
            min={5}
            max={5000}
            step={5}
            integer
            ladder={[20, 50, 100, 200, 500, 1000]}
          />
          <NumberField
            label="mean true accuracy"
            value={base}
            onChange={(v) => set({ base: v })}
            min={0.3}
            max={0.9}
            step={0.01}
          />
          <NumberField
            label="band of true accuracies"
            value={spread}
            onChange={(v) => set({ spread: v })}
            min={0}
            max={0.3}
            step={0.01}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: Math.max(0, Math.round(v)) })}
            min={0}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'templates', value: String(templates) },
        { label: 'expected development score of the chosen', value: formatNumber(study.meanChosenDev, { digits: 3 }) },
        { label: 'expected true accuracy of the chosen', value: formatNumber(study.meanChosenTrue, { digits: 3 }) },
        { label: 'overstatement', value: formatNumber(study.meanChosenDev - study.meanChosenTrue, { digits: 3 }) },
        { label: 'best true accuracy', value: formatNumber(bestTrue, { digits: 3 }) },
        { label: 'share of draws that pick the best', value: formatNumber(study.pickedBest, { digits: 2 }) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 280} narrowAspect={1.3} build={buildDraw} />
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 280}
          narrowAspect={1.3}
          build={buildCurve}
          overlay={
            <DraggableLine
              colour={t.tab2}
              axis="x"
              value={templates}
              min={1}
              max={MAX_TEMPLATES}
              step={1}
              label="number of templates"
              onChange={(v) => set({ templates: Math.min(MAX_TEMPLATES, Math.max(1, Math.round(v))) })}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
