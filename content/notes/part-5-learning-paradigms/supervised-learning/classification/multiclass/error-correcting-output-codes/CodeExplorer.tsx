import { useCallback, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Select,
  useParams,
  useTokens,
} from 'omai-render/react'
import { linspace, toFlat } from 'omai-engine/tensor'
import {
  exhaustive,
  minimumDistance,
  oneVersusOne,
  oneVersusRest,
  randomCode,
  successProbability,
  type Code,
  type CodeName,
} from './codes'

const P_GRID = toFlat(linspace(0, 0.5, 26))
const snapP = (v: number) => Number((Math.round(Math.min(0.5, Math.max(0, v)) / 0.01) * 0.01).toFixed(2))

/** Fixed order, so each code keeps its colour slot. */
const CODES: { value: CodeName; label: string }[] = [
  { value: 'ovr', label: 'one-versus-rest' },
  { value: 'ovo', label: 'one-versus-one' },
  { value: 'exhaustive', label: 'exhaustive' },
  { value: 'random', label: 'random' },
]

const pct = (v: number) => `${(100 * v).toFixed(1)}%`

/**
 * Code explorer for error-correcting output codes: the code matrix, its minimum distance, and the probability of
 * decoding the true class when each binary classifier errs independently with probability p.
 */
export function CodeExplorer() {
  const t = useTokens()
  const { values: state, set } = useParams({ k: 4, chosen: 'exhaustive' as CodeName, p: 0.1, length: 10, seed: 1 })

  const codes = useMemo(
    (): Record<Exclude<CodeName, 'random'>, Code> => ({
      ovr: oneVersusRest(state.k),
      ovo: oneVersusOne(state.k),
      exhaustive: exhaustive(state.k),
    }),
    [state.k],
  )
  const random = useMemo(() => randomCode(state.k, state.length, state.seed), [state.k, state.length, state.seed])
  const all = useMemo((): Record<CodeName, Code> => ({ ...codes, random }), [codes, random])

  const fixedEvaluators = useMemo(
    () => ({
      ovr: successProbability(codes.ovr, 11),
      ovo: successProbability(codes.ovo, 12),
      exhaustive: successProbability(codes.exhaustive, 13),
    }),
    [codes],
  )
  const randomEvaluator = useMemo(() => successProbability(random, state.seed + 1000), [random, state.seed])
  const evaluators = useMemo(
    () => ({ ...fixedEvaluators, random: randomEvaluator }),
    [fixedEvaluators, randomEvaluator],
  )

  const fixedCurves = useMemo(
    () => (['ovr', 'ovo', 'exhaustive'] as const).map((name) => P_GRID.map((q) => fixedEvaluators[name].at(q))),
    [fixedEvaluators],
  )
  const randomCurve = useMemo(() => P_GRID.map((q) => randomEvaluator.at(q)), [randomEvaluator])

  const code = all[state.chosen]
  const d = useMemo(() => minimumDistance(code), [code])
  const correctable = Math.max(0, Math.floor((d - 1) / 2))
  const success = useMemo(() => evaluators[state.chosen].at(state.p), [evaluators, state.chosen, state.p])

  const buildMatrix = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          heatmap(code, {
            x: [1, code[0].length],
            y: [1, code.length],
            smooth: 'cells',
            ramp: [...palette.diverging.negative, palette.diverging.midpoint[t.mode], ...palette.diverging.positive],
            range: [-1, 1],
            centre: 0,
            label: 'entry',
          }),
        ],
        {
          figure: fig,
          x: { label: 'column (binary classifier)' },
          y: { label: 'class' },
        },
      ),
    [code, t],
  )

  const buildCurves = useCallback(
    (fig: Figure) => {
      const curves = [...fixedCurves, randomCurve]
      const slots = [t.tab0, t.tab1, t.tab2, t.tab3]
      return cartesian(
        [
          lines(
            CODES.map((c, slot) => ({
              name: `${c.label} (L = ${all[c.value][0].length})`,
              x: P_GRID,
              y: curves[slot],
              colour: slots[slot],
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'bit error rate p', limits: [0, 0.5] },
          y: { label: 'P(correct class)', limits: [0, 1] },
        },
      )
    },
    [fixedCurves, randomCurve, all, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Redundant codes buy robustness to bit errors"
      caption={
        <>
          Each row of the matrix is a class's codeword and each column one binary classifier (red +1, blue −1, grey 0:
          the classifier never sees that class). The chart assumes every classifier is wrong independently with
          probability p and decodes to the nearest codeword, zeros counting 1/2 and ties broken at random; a classifier
          asked about a class it never saw answers with a fair coin. Real classifiers share features and training data,
          so their errors are correlated and the curves are optimistic. Codes of up to 14 columns are enumerated
          exactly; longer ones use 300 simulated inputs per class. Drag the vertical line to move p.
        </>
      }
      controls={
        <>
          <NumberField
            label="classes, K"
            value={state.k}
            onChange={(v) => set({ k: v })}
            min={3}
            max={7}
            step={1}
            integer
            slider={false}
          />
          <Select label="code shown" value={state.chosen} options={CODES} onChange={(v) => set({ chosen: v })} />
          <NumberField
            label="bit error rate, p"
            value={state.p}
            onChange={(v) => set({ p: v })}
            min={0}
            max={0.5}
            step={0.01}
            slider={false}
          />
          <NumberField
            label="random code length, L"
            value={state.length}
            onChange={(v) => set({ length: v })}
            min={3}
            max={40}
            step={1}
            integer
            slider={false}
          />
          <NumberField label="seed" value={state.seed} onChange={(v) => set({ seed: v })} min={0} step={1} integer />
        </>
      }
      readouts={[
        { label: 'columns L', value: String(code[0].length) },
        { label: 'minimum distance d', value: String(d) },
        { label: 'guaranteed corrections ⌊(d − 1)/2⌋', value: String(correctable) },
        { label: 'rate log₂K / L', value: (Math.log2(state.k) / code[0].length).toFixed(3) },
        {
          label: `P(correct class) at p = ${state.p.toFixed(2)}${evaluators[state.chosen].exact ? '' : ' (simulated)'}`,
          value: pct(success),
        },
      ]}
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <div className="min-w-0">
          <p className="mb-1 text-center text-sm font-medium">
            Code matrix: {CODES.find((c) => c.value === state.chosen)?.label}
          </p>
          <ResponsiveChart aspect={720 / 300} narrowAspect={360 / 300} narrowBelow={560} build={buildMatrix} />
        </div>
        <div className="min-w-0">
          <p className="mb-1 text-center text-sm font-medium">Probability of decoding the true class</p>
          <ResponsiveChart
            aspect={720 / 300}
            narrowAspect={360 / 300}
            narrowBelow={560}
            build={buildCurves}
            overlay={
              <DraggableLine
                axis="x"
                value={state.p}
                min={0}
                max={0.5}
                step={0.01}
                label="bit error rate p"
                onChange={(v) => set({ p: snapP(v) })}
              />
            }
          />
        </div>
      </div>
    </FigureFrame>
  )
}
