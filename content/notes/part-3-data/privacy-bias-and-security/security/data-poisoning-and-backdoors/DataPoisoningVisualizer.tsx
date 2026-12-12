import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'

type AttackType = 'backdoor' | 'clean_label' | 'label_flip'

const ATTACK_TYPE_OPTIONS: { value: AttackType; label: string }[] = [
  { value: 'backdoor', label: 'BadNets Backdoor Trigger (Trojan token/patch: Gu et al. 2019)' },
  {
    value: 'clean_label',
    label: 'Clean-Label Feature Collision (Correct labels, shifted features: Shafahi et al. 2018)',
  },
  { value: 'label_flip', label: 'Untargeted Label Flipping (Degrades global model convergence)' },
]

export function DataPoisoningVisualizer() {
  const { values, set } = useParams({
    attackType: 'backdoor' as AttackType,
    poisonBudget: 1.0,
  })

  const results = useMemo(() => {
    // Generate curves across poison budget p in [0.1, 5.0]%
    const pGrid: number[] = []
    const asrGrid: number[] = []
    const cleanAccGrid: number[] = []

    for (let p = 0.1; p <= 5.0; p += 0.2) {
      pGrid.push(p)
      let asr = 0
      let cleanAcc = 95.0

      if (values.attackType === 'backdoor') {
        // Backdoors achieve near 100% ASR rapidly while leaving clean accuracy intact
        asr = 100.0 / (1.0 + Math.exp(-2.5 * (p - 0.7)))
        cleanAcc = Math.max(90, 95.2 - 0.3 * p)
      } else if (values.attackType === 'clean_label') {
        // Clean-label requires higher budget to distort decision boundary around target
        asr = 100.0 / (1.0 + Math.exp(-1.5 * (p - 1.8)))
        cleanAcc = Math.max(89, 94.8 - 0.5 * p)
      } else {
        // Random label flipping degrades clean accuracy while having zero targeted ASR
        asr = 10.0 // Baseline random chance
        cleanAcc = Math.max(50, 95.0 - 6.5 * p)
      }

      asrGrid.push(asr)
      cleanAccGrid.push(cleanAcc)
    }

    const p = values.poisonBudget
    let currentAsr = 0
    let currentCleanAcc = 95.0
    let stealthStatus = ''

    if (values.attackType === 'backdoor') {
      currentAsr = 100.0 / (1.0 + Math.exp(-2.5 * (p - 0.7)))
      currentCleanAcc = Math.max(90, 95.2 - 0.3 * p)
      stealthStatus =
        currentCleanAcc >= 94.0 ? 'Extremely Stealthy (Invisible on Clean Validation)' : 'Moderate Anomaly'
    } else if (values.attackType === 'clean_label') {
      currentAsr = 100.0 / (1.0 + Math.exp(-1.5 * (p - 1.8)))
      currentCleanAcc = Math.max(89, 94.8 - 0.5 * p)
      stealthStatus = 'Stealthy (Labels Validated by Human Auditors)'
    } else {
      currentAsr = 10.0
      currentCleanAcc = Math.max(50, 95.0 - 6.5 * p)
      stealthStatus = 'Obvious (Readily Caught by Validation Metrics)'
    }

    return {
      pGrid,
      asrGrid,
      cleanAccGrid,
      currentP: p,
      currentAsr,
      currentCleanAcc,
      stealthStatus,
    }
  }, [values.attackType, values.poisonBudget])

  const t = useTokens()
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'Attack Success Rate (ASR on triggered inputs)',
              x: results.pGrid,
              y: results.asrGrid,
              colour: t.tab1,
              width: 2.5,
            },
          ]),
          lines([
            {
              name: 'Clean Validation Accuracy',
              x: results.pGrid,
              y: results.cleanAccGrid,
              colour: t.tab0,
              width: 2,
              dash: 'dashed',
            },
          ]),
          points([
            {
              name: 'current ASR operating point',
              x: [results.currentP],
              y: [results.currentAsr],
              colour: t.tab1,
              size: 6,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'Attack success rate and clean accuracy vs poison budget',
          x: { label: 'adversarial poisoning fraction (% of training corpus)', limits: [0, 5] },
          y: { label: 'performance metric (%)', limits: [0, 105] },
        },
      ),
    [results, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Data poisoning regimes: targeted backdoor triggers versus indiscriminate degradation"
      caption="Comparing attack dynamics across data poisoning paradigms. In backdoor trojan attacks (BadNets: Gu et al. 2019), poisoning less than 1% of training data yields an Attack Success Rate (ASR) exceeding 90% whenever the trigger is present, while clean validation accuracy remains virtually unaffected (>94%). Clean-label feature collisions (Shafahi et al. 2018) evade human inspection by keeping labels correct. In contrast, indiscriminate label flipping causes immediate degradation on standard validation splits, exposing the attack."
      controls={
        <>
          <Select
            label="attack mechanism"
            value={values.attackType}
            options={ATTACK_TYPE_OPTIONS}
            onChange={(v) => set({ attackType: v })}
          />
          <NumberField
            label="poisoning budget (% of total training dataset)"
            value={values.poisonBudget}
            onChange={(v) => set({ poisonBudget: v })}
            min={0.1}
            max={5.0}
            step={0.1}
          />
        </>
      }
      readouts={[
        { label: 'attack success rate (ASR)', value: `${results.currentAsr.toFixed(1)}%` },
        { label: 'clean validation accuracy', value: `${results.currentCleanAcc.toFixed(1)}%` },
        { label: 'auditing detectability', value: results.stealthStatus },
      ]}
    >
      <ResponsiveChart aspect={2} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}
