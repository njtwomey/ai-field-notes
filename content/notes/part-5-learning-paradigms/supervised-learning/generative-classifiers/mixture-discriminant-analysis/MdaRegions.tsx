import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import { MDA_VIEW, type MdaDataset, mdaStudy } from '../_shared/mda'

const NX = 61
const NY = 45

/**
 * LDA, QDA and mixture discriminant analysis fitted to the same two-class sample: shading is each model's posterior
 * probability of class 1, and the diamonds on the MDA panel are its fitted subclass means.
 */
export function MdaRegions() {
  const { values: s, set } = useParams({ dataset: 'moons' as MdaDataset, perClass: 3, sample: 1 })
  const t = useTokens()
  const view = MDA_VIEW[s.dataset]
  const gx = useMemo(() => Array.from(toFlat(linspace(view.x[0], view.x[1], NX))), [view])
  const gy = useMemo(() => Array.from(toFlat(linspace(view.y[0], view.y[1], NY))), [view])
  const study = useMemo(
    () => mdaStudy(s.dataset, s.perClass, s.sample, gx, gy),
    [s.dataset, s.perClass, s.sample, gx, gy],
  )

  const ramp = useMemo(
    () => [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
    [t],
  )
  const panel = useCallback(
    (z: number[][], centres: boolean) => (fig: Figure) => {
      const byClass = [0, 1].map((c) => study.x.filter((_, i) => study.y[i] === c))
      return cartesian(
        [
          // No colour bar or legend in a third of the width: they left a plot of 40 px. The caption gives the key.
          heatmap(z, { x: gx, y: gy, ramp, range: [0, 1], centre: 0.5, colourBar: false }),
          points([
            {
              name: 'class 0',
              x: byClass[0].map((r) => r[0]),
              y: byClass[0].map((r) => r[1]),
              colour: t.tab0,
              size: 5,
            },
            {
              name: 'class 1',
              x: byClass[1].map((r) => r[0]),
              y: byClass[1].map((r) => r[1]),
              colour: t.tab1,
              symbol: 'rect',
              size: 5,
            },
            ...(centres
              ? [
                  {
                    name: 'subclass means',
                    x: study.centres.flat().map((c) => c[0]),
                    y: study.centres.flat().map((c) => c[1]),
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 14,
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          legend: false,
          aspect: 'equal',
          x: { label: 'x₁', limits: view.x },
          y: { label: 'x₂', limits: view.y },
        },
      )
    },
    [study, gx, gy, ramp, t, view],
  )
  const buildLda = useMemo(() => panel(study.surfaces.lda, false), [panel, study])
  const buildQda = useMemo(() => panel(study.surfaces.qda, false), [panel, study])
  const buildMda = useMemo(() => panel(study.surfaces.mda, true), [panel, study])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One Gaussian per class against a mixture per class"
      caption="200 training points from two classes: class 0 blue circles, class 1 orange squares. Shading is each model's posterior probability of class 1, from blue (0) through the neutral colour (0.5, the decision boundary) to red (1). LDA fits one Gaussian per class with a shared covariance, QDA one Gaussian per class with its own covariance, and MDA a mixture of Gaussians per class whose subclasses share one covariance (diamonds: the fitted subclass means). With one subclass per class MDA is LDA. On the moons and the stripes neither LDA nor QDA can bend its boundary enough, and MDA approaches the Bayes error with two to four subclasses. On XOR, QDA already succeeds: each class's two blobs form one elongated cloud whose covariance points the right way. Test errors use 4,000 fresh points."
      controls={
        <>
          <Select
            label="data"
            value={s.dataset}
            onChange={(v) => set({ dataset: v as MdaDataset })}
            options={[
              { value: 'moons', label: 'two moons' },
              { value: 'stripes', label: 'stripes (alternating blobs)' },
              { value: 'xor', label: 'XOR blobs' },
            ]}
          />
          <NumberField
            label="subclasses per class"
            value={s.perClass}
            onChange={(v) => set({ perClass: v })}
            min={1}
            max={8}
            step={1}
            integer
          />
          <NumberField
            label="sample"
            value={s.sample}
            onChange={(v) => set({ sample: v })}
            min={1}
            max={99}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'LDA test error', value: formatNumber(study.errors.lda) },
        { label: 'QDA test error', value: formatNumber(study.errors.qda) },
        { label: 'MDA test error', value: formatNumber(study.errors.mda) },
        { label: 'Bayes error', value: formatNumber(study.bayes) },
        { label: 'EM steps', value: String(study.emSteps) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-3">
        <div className="min-w-0">
          <p className="mb-1 text-center text-xs text-muted-foreground">LDA</p>
          <ResponsiveChart square build={buildLda} />
        </div>
        <div className="min-w-0">
          <p className="mb-1 text-center text-xs text-muted-foreground">QDA</p>
          <ResponsiveChart square build={buildQda} />
        </div>
        <div className="min-w-0">
          <p className="mb-1 text-center text-xs text-muted-foreground">MDA</p>
          <ResponsiveChart square build={buildMda} />
        </div>
      </div>
    </FigureFrame>
  )
}
