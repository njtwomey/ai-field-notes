import { useCallback, useMemo } from 'react'
import { cartesian, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const PEOPLE = 1000
const COLUMNS = 50

const percent = (v: number) => `${v}%`

/** A population of 1,000 as a grid, split by disease status and test result. Positives are highlighted. */
export function NaturalFrequencies() {
  const tk = useTokens()
  const { values: state, set } = useParams({ prevalence: 1, sensitivity: 99, specificity: 95 })

  const result = useMemo(() => {
    const sick = Math.round((PEOPLE * state.prevalence) / 100)
    const truePos = Math.round((sick * state.sensitivity) / 100)
    const falseNeg = sick - truePos
    const healthy = PEOPLE - sick
    const falsePos = Math.round((healthy * (100 - state.specificity)) / 100)
    const trueNeg = healthy - falsePos
    // Lay people out in reading order, grouped so each outcome forms one block.
    const groups: [string, number, number][] = [
      ['true positive', truePos, 0],
      ['missed (false negative)', falseNeg, 2],
      ['false positive', falsePos, 1],
      ['true negative', trueNeg, -1],
    ]
    let index = 0
    const cells = groups.map(([name, count, slot]) => {
      const ids = Array.from({ length: count }, () => index++)
      return { name, slot, x: ids.map((i) => i % COLUMNS), y: ids.map((i) => -Math.floor(i / COLUMNS)) }
    })
    const exact =
      (state.sensitivity * state.prevalence) /
      (state.sensitivity * state.prevalence + (100 - state.specificity) * (100 - state.prevalence))
    return { truePos, falsePos, falseNeg, cells, exact }
  }, [state.prevalence, state.sensitivity, state.specificity])

  const build = useCallback(
    (fig: Figure) => {
      const colourOf = (slot: number) => [tk.tab0, tk.tab1, tk.tab2][slot] ?? tk.muted
      return cartesian(
        [
          points(
            result.cells
              .filter((g) => g.x.length > 0)
              .map((g) => ({ name: g.name, x: g.x, y: g.y, colour: colourOf(g.slot), size: 6 })),
          ),
        ],
        {
          figure: fig,
          x: { limits: [-1, COLUMNS], show: false, splitLine: false },
          y: { limits: [-PEOPLE / COLUMNS, 1], show: false, splitLine: false },
        },
      )
    },
    [result.cells, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="1,000 people take the test"
      caption="Each mark is a person: true positives blue, false positives orange, missed cases green and true negatives grey. The readouts give the share of positives who are sick, $P(D \mid +)$. Lower the prevalence: the false positives, drawn from the large healthy majority, soon outnumber the true positives."
      controls={
        <>
          <NumberField
            label="prevalence"
            value={state.prevalence}
            onChange={(prevalence) => set({ prevalence })}
            min={0.1}
            max={50}
            step={0.1}
            format={percent}
          />
          <NumberField
            label="sensitivity P(+ | D)"
            value={state.sensitivity}
            onChange={(sensitivity) => set({ sensitivity })}
            min={50}
            max={100}
            step={0.5}
            format={percent}
          />
          <NumberField
            label="specificity P(− | not D)"
            value={state.specificity}
            onChange={(specificity) => set({ specificity })}
            min={50}
            max={100}
            step={0.5}
            format={percent}
          />
        </>
      }
      readouts={[
        { label: 'positives', value: result.truePos + result.falsePos },
        { label: 'of which sick', value: result.truePos },
        { label: 'P(D | +)', value: `${formatNumber(100 * result.exact)}%` },
      ]}
    >
      <ResponsiveChart aspect={720 / 240} narrowAspect={2} build={build} />
    </FigureFrame>
  )
}
