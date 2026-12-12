import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { boundarySegment, crowdLearning, type Pipeline, TRAIN, WORKERS } from '../_shared/raykar'

const HALF = 4

const NAMES: Record<Pipeline, string> = {
  majority: 'majority vote, then fit',
  twoStage: 'Dawid–Skene, then fit',
  joint: 'joint EM (Raykar et al.)',
  gold: 'true labels',
}

/**
 * Logistic regressions trained on a crowd's labels: on the majority vote, on the Dawid–Skene posterior, and jointly with
 * the annotators by the EM of Raykar et al., beside one trained on the true labels. Crowds come from the engine's
 * crowdLabels generator; the features are two Gaussian clusters.
 */
export function CrowdClassifier() {
  const t = useTokens()
  const { values, set } = useParams({ perItem: 1, spammers: 0.2, adversaries: 0.2, seed: 2 })
  const { perItem, spammers, adversaries, seed } = values
  const r = useMemo(
    () => crowdLearning({ perItem, spammers, adversaries, seed }),
    [perItem, spammers, adversaries, seed],
  )

  const build = useCallback(
    (fig: Figure) => {
      const cls = (c: number) => {
        const idx = r.truth.flatMap((y, i) => (y === c ? [i] : []))
        return {
          name: `class ${c}`,
          x: idx.map((i) => r.x1[i]),
          y: idx.map((i) => r.x2[i]),
          colour: c === 1 ? t.tab1 : t.tab0,
          size: 4,
          opacity: 0.6,
        }
      }
      const colour: Record<Pipeline, string> = { majority: t.tab2, twoStage: t.tab3, joint: t.tab4, gold: t.fg }
      const boundaries = (Object.keys(NAMES) as Pipeline[]).map((p) => ({
        name: NAMES[p],
        ...boundarySegment(r.boundary[p], HALF),
        colour: colour[p],
        width: p === 'gold' ? 1.5 : 2.5,
        ...(p === 'gold' ? { dash: 'dashed' as const } : {}),
      }))
      return cartesian(
        [points([cls(0), cls(1)].filter((s) => s.x.length > 0)), lines(boundaries.filter((b) => b.x.length > 0))],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x₁', limits: [-HALF, HALF] },
          y: { label: 'x₂', limits: [-HALF, HALF] },
        },
      )
    },
    [t, r],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Training a classifier on crowd labels"
      controls={
        <>
          <NumberField
            label="workers per item"
            value={perItem}
            onChange={(v) => set({ perItem: v })}
            min={1}
            max={WORKERS}
            integer
            slider={false}
          />
          <NumberField
            label="share of spammers"
            value={spammers}
            onChange={(v) => set({ spammers: v })}
            min={0}
            max={0.6}
            step={0.1}
            slider={false}
          />
          <NumberField
            label="share of adversaries"
            value={adversaries}
            onChange={(v) => set({ adversaries: v })}
            min={0}
            max={0.4}
            step={0.1}
            slider={false}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            integer
            slider={false}
          />
        </>
      }
      caption={`${TRAIN} training items in two Gaussian classes (colour shows the true class, which no method sees). ${WORKERS} workers from the engine's crowdLabels generator label them: spammers answer at random, adversaries give the wrong class with the honest workers' skill, and honest workers are right with probability 0.8 on average. Four logistic regressions are fitted: to the majority vote, to the Dawid–Skene posterior (soft targets), jointly with every worker's sensitivity and specificity by the EM of Raykar et al., and to the true labels (dashed). Accuracy is measured on 2000 fresh items. With one label per item no two workers ever label the same item, so Dawid–Skene has no agreement to learn from and its posterior is useless; the joint EM judges each worker against the classifier instead, finds the adversaries and inverts their votes. With the defaults the majority-vote classifier scores 0.73 and the joint one 0.88, the same as training on the true labels. With three or more workers per item the two-stage pipeline catches up.`}
      readouts={[
        ...(Object.keys(NAMES) as Pipeline[]).map((p) => ({
          label: `test, ${NAMES[p]}`,
          value: formatNumber(r.test[p]),
        })),
        { label: 'training labels right, majority vote', value: formatNumber(r.labels.majority) },
        { label: 'Dawid–Skene', value: formatNumber(r.labels.twoStage) },
        { label: 'joint EM', value: formatNumber(r.labels.joint) },
      ]}
    >
      <div className="mx-auto w-full max-w-md">
        <ResponsiveChart square build={build} />
      </div>
    </FigureFrame>
  )
}
