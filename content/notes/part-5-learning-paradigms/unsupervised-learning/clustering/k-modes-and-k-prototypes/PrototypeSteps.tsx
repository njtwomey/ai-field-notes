import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Toggle,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  describe,
  kPrototypesTrace,
  WORKED,
  WORKED_CATEGORICAL,
  WORKED_LEVELS,
  WORKED_NAMES,
} from '../_shared/categorical'

type Start = 'AF' | 'AD' | 'BC'

const START_OPTIONS = [
  { value: 'AF', label: 'A and F' },
  { value: 'AD', label: 'A and D' },
  { value: 'BC', label: 'B and C' },
] as const satisfies readonly { value: Start; label: string }[]

const START_ROWS: Record<Start, number[]> = { AF: [0, 5], AD: [0, 3], BC: [1, 2] }

/**
 * k-modes and k-prototypes on the six records of the worked example, one half-step per frame: each assignment puts
 * every record with its least dissimilar prototype, each update moves the prototypes to the cluster modes (and the mean
 * price). The table shows each record's dissimilarity to both prototypes; the chart shows the cost.
 */
export function PrototypeSteps() {
  const t = useTokens()
  const { values, set } = useParams({ price: false as boolean, gamma: 1, start: 'AF' as Start })
  const rows = values.price ? WORKED : WORKED_CATEGORICAL
  const states = useMemo(
    () => kPrototypesTrace(rows, START_ROWS[values.start], values.gamma),
    [rows, values.start, values.gamma],
  )
  const pb = usePlayback(states.length, { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [states, pause, seek])
  const at = Math.min(pb.frame, states.length - 1)
  const state = states[at]
  const colours = [t.tab0, t.tab1]

  const build = useCallback(
    (fig: Figure) => {
      const xs = states.map((_, i) => i)
      const ys = states.map((s) => s.cost)
      return cartesian(
        [
          lines([{ name: 'cost', x: xs, y: ys, colour: t.muted, width: 1.5 }]),
          points([
            { name: 'cost after each half-step', x: xs, y: ys, colour: t.muted, size: 6 },
            { name: 'this step', x: [at], y: [state.cost], colour: t.fg, symbol: 'diamond', size: 14 },
          ]),
        ],
        {
          figure: fig,
          legend: false,
          x: {
            label: 'half-step',
            limits: [-0.5, Math.max(1, states.length - 0.5)],
            ticks: { interval: 1 },
            format: (v: number) => (Number.isInteger(v) ? String(v) : ''),
          },
          y: { label: 'cost', limits: [0, 1.1 * Math.max(...ys, 1)] },
        },
      )
    },
    [states, at, state.cost, t],
  )

  const cell = 'px-2 py-1'
  return (
    <FigureFrame
      width="fill"
      height="auto"
      playback={pb}
      title="k-modes and k-prototypes, half-step by half-step"
      caption={`The six records of the worked example and $k = 2$, starting from two of the records as prototypes. The table gives each record's dissimilarity to both prototypes; the chart traces the cost after each half-step (grey), with the current one as an ink diamond. Step through with the player. Each assignment puts every record with the prototype of least dissimilarity, the number of mismatched categorical attributes${values.price ? ' times $\\gamma$ plus the squared difference in price' : ''}; each update replaces each prototype by the most frequent level of every attribute in its cluster${values.price ? ' and the mean price' : ''}, with ties going to the level listed first. The cost, the total dissimilarity of the records to their own prototypes, never rises. Switch the price on to run k-prototypes, and change $\\gamma$: F, a blue square of price 4, joins the red records when $\\gamma$ is below 3.375.`}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <Toggle label="include price (k-prototypes)" value={values.price} onChange={(v) => set({ price: v })} />
            <NumberField
              label="$\gamma$, weight of a mismatch"
              value={values.gamma}
              onChange={(v) => set({ gamma: v })}
              min={0}
              max={10}
              step={0.125}
              ladder={[0.5, 1, 2, 3, 3.5, 5]}
              disabled={!values.price}
            />
            <Select
              label="starting prototypes"
              value={values.start}
              options={START_OPTIONS}
              onChange={(v) => set({ start: v })}
            />
          </div>
          <Player
            controller={pb}
            stamp={(f) => `half-step ${Math.min(f, states.length - 1)} of ${states.length - 1}`}
          />
        </div>
      }
      readouts={[
        { label: 'step', value: state.phase === 'assign' ? 'assign records' : 'update prototypes' },
        { label: 'cost', value: formatNumber(state.cost) },
        {
          label: 'prototypes',
          value: state.prototypes.map((p) => describe(p.categorical, p.numeric)).join('; '),
        },
      ]}
    >
      <div className="h-64 overflow-auto">
        <table className="w-full text-left text-xs tabular-nums">
          <thead>
            <tr className="text-muted-foreground">
              <th className={cell}>record</th>
              <th className={cell}>colour</th>
              <th className={cell}>shape</th>
              <th className={cell}>size</th>
              <th className={cell}>price</th>
              <th className={`${cell} text-right`}>to P1</th>
              <th className={`${cell} text-right`}>to P2</th>
              <th className={cell}>cluster</th>
            </tr>
          </thead>
          <tbody>
            {WORKED.categorical.map((codes, i) => {
              const l = state.labels[i]
              return (
                <tr key={WORKED_NAMES[i]}>
                  <td className={cell}>{WORKED_NAMES[i]}</td>
                  {codes.map((c, a) => (
                    <td key={a} className={cell}>
                      {WORKED_LEVELS[a][c]}
                    </td>
                  ))}
                  <td className={`${cell} ${values.price ? '' : 'text-muted-foreground line-through'}`}>
                    {WORKED.numeric[i][0]}
                  </td>
                  {state.dissimilarities[i].map((d, j) => (
                    <td key={j} className={`${cell} text-right ${j === l ? 'font-semibold' : ''}`}>
                      {formatNumber(d)}
                    </td>
                  ))}
                  <td className={cell}>
                    <span style={{ color: colours[l] }}>●</span> {l + 1}
                  </td>
                </tr>
              )
            })}
            {state.prototypes.map((p, j) => (
              <tr key={`P${j + 1}`} className="border-t font-medium">
                <td className={cell}>
                  <span style={{ color: colours[j] }}>◆</span> P{j + 1}
                </td>
                {p.categorical.map((c, a) => (
                  <td key={a} className={cell}>
                    {WORKED_LEVELS[a][c]}
                  </td>
                ))}
                <td className={cell}>{values.price ? formatNumber(p.numeric[0]) : '–'}</td>
                <td className={cell} colSpan={3} />
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <ResponsiveChart aspect={720 / 220} build={build} />
    </FigureFrame>
  )
}
