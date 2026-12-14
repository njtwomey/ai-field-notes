import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'

type ViewMode = 'approval_censoring' | 'reject_inference'

const VIEW_MODE_OPTIONS: { value: ViewMode; label: string }[] = [
  { value: 'approval_censoring', label: 'Selective Labels: Observed Approved vs Unobserved Rejects' },
  { value: 'reject_inference', label: 'Exploration Slice: Randomized Passes Reveal Counterfactual Truth' },
]

export function SelectiveLabelsVisualizer() {
  const { values, set } = useParams({
    viewMode: 'approval_censoring' as ViewMode,
    approvalCutoff: 620,
    explorationRate: 0.05,
  })

  const results = useMemo(() => {
    const scores: number[] = []
    const trueDefaultProb: number[] = []
    const observedDefaultProb: number[] = []

    const tau = values.approvalCutoff
    const eps = values.explorationRate

    let totalApplicants = 0
    let totalApproved = 0
    let approvedDefaults = 0
    let rejectedDefaults = 0
    let totalRejected = 0
    let explorationCount = 0

    for (let s = 450; s <= 800; s += 10) {
      scores.push(s)
      // Logistic ground truth default rate
      const logit = -0.018 * (s - 580)
      const pDef = 1.0 / (1.0 + Math.exp(-logit))
      trueDefaultProb.push(pDef * 100.0)

      // Assume applicant density roughly normal centered at 600
      const weight = Math.exp(-0.5 * Math.pow((s - 600) / 70, 2))
      totalApplicants += weight

      if (s >= tau) {
        // Deterministically approved
        observedDefaultProb.push(pDef * 100.0)
        totalApproved += weight
        approvedDefaults += weight * pDef
      } else {
        totalRejected += weight
        rejectedDefaults += weight * pDef

        if (values.viewMode === 'reject_inference' && eps > 0) {
          // Explored slice reveals default probability with slight noise
          observedDefaultProb.push(pDef * 100.0)
          explorationCount += weight * eps
        } else {
          // Unobserved: zero data available
          observedDefaultProb.push(0.0)
        }
      }
    }

    const approvalRatePct = (totalApproved / totalApplicants) * 100.0
    const approvedDefaultRate = totalApproved > 0 ? (approvedDefaults / totalApproved) * 100.0 : 0
    const rejectedDefaultRate = totalRejected > 0 ? (rejectedDefaults / totalRejected) * 100.0 : 0

    const cutoffX = [tau, tau]
    const cutoffY = [0, 85]

    return {
      scores,
      trueDefaultProb,
      observedDefaultProb,
      cutoffX,
      cutoffY,
      approvalRatePct,
      approvedDefaultRate,
      rejectedDefaultRate,
      explorationCount: Math.round(explorationCount * 100),
    }
  }, [values.approvalCutoff, values.explorationRate, values.viewMode])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'Latent Population Truth $P(\\text{default} \\mid X)$',
              x: results.scores,
              y: results.trueDefaultProb,
              colour: t.tab0,
              width: 2.5,
            },
          ]),
          lines([
            {
              name: 'Approval Threshold Cutoff ($\\tau$)',
              x: results.cutoffX,
              y: results.cutoffY,
              colour: t.tab2,
              width: 2,
              dash: 'dashed',
            },
          ]),
          ...(values.viewMode === 'approval_censoring'
            ? [
                points([
                  {
                    name: 'Observed Training Labels',
                    x: results.scores.filter((s) => s >= values.approvalCutoff),
                    y: results.observedDefaultProb.filter((_, idx) => results.scores[idx] >= values.approvalCutoff),
                    colour: t.tab0,
                    size: 7,
                  },
                ]),
              ]
            : [
                points([
                  {
                    name: 'Exploration-Assisted Labels',
                    x: results.scores,
                    y: results.observedDefaultProb,
                    colour: t.tab1,
                    size: 6,
                  },
                ]),
              ]),
        ],
        {
          figure: fig,
          title: 'Ground Truth Default Curve vs Observed Label Support',
          x: { label: 'Credit Score / Underwriting Feature X (Cutoff tau)', limits: [440, 810] },
          y: { label: 'Default Rate (%)', limits: [0, 90] },
        },
      ),
    [results, values, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The Selective Labels Dilemma: Missing Outcomes on Rejected Applications"
      caption="The default probability of loan applicants against their underwriting score (blue line), with the approval cutoff $\tau$ (green, dashed). In the selective-labels view only approved applicants, those at or above $\tau$, have observed outcomes (blue markers); below $\tau$ nothing is observed, so a model trained on these labels never sees the high default rates of the rejected. The exploration view approves a random fraction $\epsilon$ of the rejected applicants, whose outcomes reveal the default rate below $\tau$ (orange markers). The readouts give the approval rate and the default rates of the approved and rejected pools."
      controls={
        <>
          <Select
            label="selective labels view"
            value={values.viewMode}
            options={VIEW_MODE_OPTIONS}
            onChange={(v) => set({ viewMode: v })}
          />
          <NumberField
            label="underwriting score approval threshold $\tau$ (applicants below $\tau$ rejected)"
            value={values.approvalCutoff}
            onChange={(v) => set({ approvalCutoff: v })}
            min={520}
            max={720}
            step={10}
            integer
          />
          <NumberField
            label="randomized exploration pass rate on rejected pool $\epsilon$"
            value={values.explorationRate}
            onChange={(v) => set({ explorationRate: v })}
            min={0.0}
            max={0.15}
            step={0.01}
          />
        </>
      }
      readouts={[
        { label: 'Portfolio Approval Rate', value: `${results.approvalRatePct.toFixed(1)}%` },
        { label: 'Observed Approved Defaults', value: `${results.approvedDefaultRate.toFixed(1)}%` },
        { label: 'Latent Rejected Defaults', value: `${results.rejectedDefaultRate.toFixed(1)}% (Unobserved)` },
        {
          label: 'Exploration Benefit',
          value:
            values.viewMode === 'reject_inference'
              ? `Epsilon pass identifies unobservables`
              : 'Zero label visibility below tau',
        },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
