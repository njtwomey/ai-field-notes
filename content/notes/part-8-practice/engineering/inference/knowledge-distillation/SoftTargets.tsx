import { useCallback, useMemo } from 'react'
import type { Figure } from 'omai-render/figure'
import { cartesian, columns } from 'omai-render/charts'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { entropy } from 'omai-engine/information'
import { div, item, softmax, toFlat } from 'omai-engine/tensor'

/** Illustrative teacher logits for an image of a handwritten 7 that also looks a little like a 1 and a 2. */
const LOGITS = [-2, 3.5, 4, 0.5, -1, -0.5, -3, 10, -1.5, 1]
const CLASSES = LOGITS.map((_, i) => i)

export function SoftTargets() {
  const t = useTokens()
  const { values, set } = useParams({ temp: 1 })
  const p = useMemo(() => Array.from(toFlat(softmax(div(LOGITS, values.temp)))), [values.temp])
  const bits = item(entropy(p, { base: 2 }))

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [columns([{ name: 'teacher probability', x: CLASSES, height: p, width: 0.8, colour: t.tab0, opacity: 0.75 }])],
        {
          figure: fig,
          legend: false,
          x: { label: 'class', limits: [-0.5, 9.5], ticks: { interval: 1 } },
          y: { label: 'probability', limits: [0, 1] },
        },
      ),
    [p, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Teacher probabilities at temperature $T$"
      purpose="Raise the temperature to see the teacher's probabilities on the other classes appear."
      controls={
        <NumberField
          label="temperature $T$"
          value={values.temp}
          onChange={(v) => set({ temp: v })}
          min={0.5}
          max={20}
          step={0.1}
        />
      }
      readouts={[
        { label: 'p(7)', value: formatNumber(p[7]) },
        { label: 'p(2)', value: formatNumber(p[2]) },
        { label: 'p(6)', value: formatNumber(p[6]) },
        { label: 'entropy', value: `${formatNumber(bits)} bits` },
        { label: 'soft-target gradient scale 1/T²', value: formatNumber(1 / values.temp ** 2) },
      ]}
      caption="At $T = 1$ the teacher puts almost all probability on 7, and the student learns little beyond the hard label. Raising $T$ divides every logit by $T$ before the softmax, which reveals that this 7 resembles a 2 and a 1 far more than a 6. The largest class stays the same at every $T$."
    >
      <ResponsiveChart aspect={720 / 280} narrowAspect={1.6} build={build} />
    </FigureFrame>
  )
}
