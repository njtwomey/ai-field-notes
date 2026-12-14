import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type OpsLens = 'gold_monitor' | 'fatigue_drift' | 'funnel'

const OPS_LENS_OPTIONS: { value: OpsLens; label: string }[] = [
  { value: 'gold_monitor', label: 'Gold Trap Monitoring & Rater Quarantining' },
  { value: 'fatigue_drift', label: 'Longitudinal Fatigue Drift (Speed vs Error Surge)' },
  { value: 'funnel', label: 'Multi-Tier Escalation Funnel & Unit Cost' },
]

type QuarantineAction = 'auto' | 'none'

const QUARANTINE_ACTION_OPTIONS: { value: QuarantineAction; label: string }[] = [
  { value: 'auto', label: 'Automated Quarantining & Throttling Enabled' },
  { value: 'none', label: 'No Automatic Filtering (Polluted Dataset)' },
]

export function AnnotationOperationsVisualizer() {
  const { values, set } = useParams({
    opsLens: 'gold_monitor' as OpsLens,
    goldCutoff: 80,
    quarantineAction: 'auto' as QuarantineAction,
  })

  const { opsLens, goldCutoff, quarantineAction } = values

  const results = useMemo(() => {
    if (opsLens === 'gold_monitor') {
      // 5 annotators: A1, A2, A3, A4, A5
      const raters = [1, 2, 3, 4, 5]
      const goldAccuracies = [96.0, 92.0, 74.0, 48.0, 88.0]
      const cutoffLine = raters.map(() => goldCutoff)

      const passing = goldAccuracies.filter((a) => a >= goldCutoff).length
      const quarantined = 5 - passing

      return {
        x: raters,
        y: goldAccuracies,
        baseline: cutoffLine,
        stat1: `${passing} raters approved, ${quarantined} quarantined`,
        stat2:
          quarantineAction === 'auto'
            ? 'Annotator 4 (Spammer) & Annotator 3 (Fatigued) revoked'
            : 'All noisy labels leak into training set',
        alert: quarantined > 0 ? 'Quality gate triggered: Low-performing raters isolated' : 'All raters pass threshold',
      }
    } else if (opsLens === 'fatigue_drift') {
      // 8 time intervals across a 4-hour session (every 30 mins)
      const periods = [1, 2, 3, 4, 5, 6, 7, 8]
      // Task speed drops from 40s to 12s (rushing)
      // Error rate surges from 4% to 26%
      const errorRates = [4.0, 4.5, 5.0, 6.2, 9.5, 14.0, 21.0, 27.5]
      const baselineTolerance = periods.map(() => 8.0)

      return {
        x: periods,
        y: errorRates,
        baseline: baselineTolerance,
        stat1: 'Hour 1-2: 4.8% error rate (Nominal)',
        stat2: 'Hour 3-4: 24.2% error rate (Fatigue spike)',
        alert: 'Recommend enforcing 10-minute rest breaks after 90 minutes of continuous labeling',
      }
    } else {
      // Escalation funnel: 4 stages
      // 1: Ingested Batch (10,000 tasks, $0 cost)
      // 2: Tier 1 Crowd Consensus (8,200 accepted at $0.15/ea)
      // 3: Tier 2 Senior Adjudication (1,800 escalated at $1.20/ea)
      // 4: Golden Trap Re-checks (500 audits at $0.40/ea)
      const stages = [1, 2, 3, 4]
      const volumePct = [100.0, 82.0, 18.0, 5.0]
      const targetLine = stages.map(() => 15.0)

      return {
        x: stages,
        y: volumePct,
        baseline: targetLine,
        stat1: 'Total Batch Cost: $3,590 for 10,000 items',
        stat2: 'Effective Unit Cost: $0.36 per gold-standard label',
        alert: 'Escalation routing preserves budget by directing expensive experts only to ambiguous ties',
      }
    }
  }, [opsLens, goldCutoff, quarantineAction])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'Threshold / Baseline Tolerance',
              x: results.x,
              y: results.baseline,
              colour: t.tab2,
              width: 1.8,
              dash: 'dashed',
            },
          ]),
          ...(opsLens === 'fatigue_drift'
            ? [lines([{ name: 'Error Trajectory Over Time', x: results.x, y: results.y, colour: t.tab0, width: 2.5 }])]
            : [points([{ name: 'Observed Metric Performance', x: results.x, y: results.y, colour: t.tab0, size: 8 }])]),
        ],
        {
          figure: fig,
          title: 'Annotation Operations Metric Profile',
          x: {
            label:
              opsLens === 'gold_monitor'
                ? 'Annotator Identity (A1: Senior, A2: Good, A3: Fatigued, A4: Spammer, A5: Average)'
                : opsLens === 'fatigue_drift'
                  ? '30-Minute Shift Intervals (Intervals 1-4: Fresh, 5-8: Fatigued)'
                  : 'Escalation Pipeline Stage (1: Raw, 2: Tier 1 Consensus, 3: Adjudication, 4: Audit)',
            limits: opsLens === 'gold_monitor' ? [0.5, 5.5] : opsLens === 'fatigue_drift' ? [0.5, 8.5] : [0.5, 4.5],
          },
          y: {
            label:
              opsLens === 'gold_monitor'
                ? 'Rolling Accuracy on Gold Trap Questions (%)'
                : opsLens === 'fatigue_drift'
                  ? 'Empirical Annotation Error Rate (%)'
                  : 'Pipeline Volume Share (%)',
            limits: [0, 105],
          },
        },
      ),
    [results, opsLens, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Annotation Operations & Quality Control Explorer"
      caption="Three views, chosen with the selector, each drawn from illustrative values. Gold monitoring: the accuracy of each of five annotators on hidden gold questions (blue) against the minimum accuracy cutoff (green, dashed); annotators below the line are quarantined, and the enforcement choice changes only the readouts. Fatigue: the error rate over eight 30-minute intervals of one session (blue line), which crosses the tolerance of 8% (green, dashed) after the fourth interval. Escalation funnel: the share of items that reach each of four review stages (blue) against a target of 15% (green, dashed)."
      controls={
        <>
          <Select
            label="operational monitoring lens"
            value={values.opsLens}
            options={OPS_LENS_OPTIONS}
            onChange={(v) => set({ opsLens: v })}
          />
          <NumberField
            label="minimum gold accuracy cutoff (%)"
            value={values.goldCutoff}
            onChange={(v) => set({ goldCutoff: v })}
            min={60}
            max={90}
            step={5}
            integer
          />
          <Select
            label="quarantine enforcement"
            value={values.quarantineAction}
            options={QUARANTINE_ACTION_OPTIONS}
            onChange={(v) => set({ quarantineAction: v })}
          />
        </>
      }
      readouts={[
        { label: 'Operational Status', value: results.stat1 },
        { label: 'Quality Diagnostic', value: results.stat2 },
        {
          label: (
            <>
              <span
                aria-hidden
                className="mr-1.5 inline-block size-2 rounded-full"
                style={{ background: opsLens === 'gold_monitor' && goldCutoff > 85 ? t.tab3 : t.tab0 }}
              />
              Policy Recommendation
            </>
          ),
          value: results.alert,
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
