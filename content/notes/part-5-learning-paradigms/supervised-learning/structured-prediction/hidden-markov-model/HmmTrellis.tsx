import { useCallback, useMemo, useState } from 'react'
import { cartesian, heatmap, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { Button } from '@/components/ui/button'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { forwardBackward, viterbi, type Hmm } from './hmm'

const START = [3, 6, 6, 6, 1, 6, 6, 2, 4, 1]
const STATES = [0, 1]
const fmt = (v: number) => v.toFixed(3)

/** Faces 1–6 from the fair die (state 0) or the loaded die (state 1), which favours six. */
function casino(toLoaded: number, toFair: number, six: number): Hmm {
  const stationaryLoaded = toLoaded / (toLoaded + toFair)
  return {
    initial: [1 - stationaryLoaded, stationaryLoaded],
    transition: [
      [1 - toLoaded, toLoaded],
      [toFair, 1 - toFair],
    ],
    emission: [Array(6).fill(1 / 6), [...Array(5).fill((1 - six) / 5), six]],
  }
}

/**
 * The trellis of a short dice sequence: posterior marginals p(y_n | x) as a heatmap with the Viterbi path on top,
 * filtering against smoothing, and the α, ψ, β vectors themselves. Click a roll to change its face.
 */
export function HmmTrellis() {
  const t = useTokens()
  const { values, set } = useParams({ toLoaded: 0.05, toFair: 0.1, six: 0.5 })
  const { toLoaded, toFair, six } = values
  const [rolls, setRolls] = useState(START)

  const r = useMemo(() => {
    const m = casino(toLoaded, toFair, six)
    const xs = rolls.map((f) => f - 1)
    const fb = forwardBackward(m, xs)
    const vit = viterbi(m, xs)
    return { fb, vit }
  }, [toLoaded, toFair, six, rolls])

  const positions = useMemo(() => rolls.map((_, n) => n + 1), [rolls])
  const cycle = (n: number) => setRolls((rs) => rs.map((f, i) => (i === n ? (f % 6) + 1 : f)))

  // Heatmap rows are states (0 fair at the bottom, 1 loaded), columns positions: z[state][n] = p(y_n = state | x).
  const surface = useMemo(
    () =>
      heatmap(
        STATES.map((v) => r.fb.marginal.map((p) => p[v])),
        {
          x: positions,
          y: STATES,
          smooth: 'cells',
          range: [0, 1],
          ramp: palette.sequential,
          label: '$p(y_n \\mid \\mathbf{x})$',
        },
      ),
    [r, positions],
  )
  const buildTrellis = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          lines([{ name: 'Viterbi path', x: positions, y: r.vit.path, colour: t.fg, width: 2, markers: true }]),
        ],
        {
          figure: fig,
          x: { label: 'position $n$', limits: [0.5, positions.length + 0.5], ticks: { interval: 1 } },
          y: { label: 'die (0 fair, 1 loaded)', limits: [-0.5, 1.5], ticks: { interval: 1 } },
        },
      ),
    [surface, positions, r, t],
  )
  const buildFilter = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'filtering $p(\\mathrm{loaded} \\mid x_1, \\dots, x_n)$',
              x: positions,
              y: r.fb.filtered.map((p) => p[1]),
              colour: t.tab1,
              width: 2,
            },
            {
              name: 'smoothing $p(\\mathrm{loaded} \\mid \\mathbf{x})$',
              x: positions,
              y: r.fb.marginal.map((p) => p[1]),
              colour: t.tab0,
              width: 2,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'position $n$', limits: [1, positions.length] },
          y: { label: '$p(\\mathrm{loaded})$', limits: [0, 1] },
        },
      ),
    [positions, r, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Forward–backward and Viterbi on a short sequence"
      caption="Top: the posterior probability of each die at each roll (dark = probable), with the Viterbi path drawn on top in ink. Middle: filtering (orange) uses only the rolls so far ($\alpha \odot \psi$); smoothing (blue) also uses the rolls after ($\alpha \odot \psi \odot \beta$), so it can revise an early roll once later rolls arrive. Bottom: the normalised vectors themselves, in a table. Click a roll to change its face, and move the sliders to change the model."
      controls={
        <>
          <NumberField
            label="P(fair → loaded)"
            value={toLoaded}
            onChange={(v) => set({ toLoaded: v })}
            min={0.01}
            max={0.5}
            step={0.01}
          />
          <NumberField
            label="P(loaded → fair)"
            value={toFair}
            onChange={(v) => set({ toFair: v })}
            min={0.01}
            max={0.5}
            step={0.01}
          />
          <NumberField
            label="P(six | loaded)"
            value={six}
            onChange={(v) => set({ six: v })}
            min={0.2}
            max={0.95}
            step={0.01}
          />
        </>
      }
      readouts={[
        { label: 'log p(x)', value: formatNumber(r.fb.logZ) },
        { label: 'Viterbi log p(x, y*)', value: formatNumber(r.vit.logProbability) },
        { label: 'Viterbi path', value: r.vit.path.map((s) => (s ? 'L' : 'F')).join('') },
        { label: 'max-marginal path', value: r.fb.marginal.map((p) => (p[1] > 0.5 ? 'L' : 'F')).join('') },
      ]}
    >
      <div className="flex flex-col gap-3">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="mr-1 text-xs text-muted-foreground">rolls x₁ … x₁₀</span>
          {rolls.map((f, n) => (
            <Button
              key={n}
              variant="outline"
              size="icon-sm"
              onClick={() => cycle(n)}
              aria-label={`roll ${n + 1}: ${f}`}
            >
              {f}
            </Button>
          ))}
        </div>
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.6} build={buildTrellis} />
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.6} build={buildFilter} />
        <div className="overflow-x-auto rounded-lg border">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>n</TableHead>
                <TableHead>xₙ</TableHead>
                <TableHead>αₙ (fair, loaded)</TableHead>
                <TableHead>ψₙ</TableHead>
                <TableHead>βₙ</TableHead>
                <TableHead>p(yₙ | x)</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {rolls.map((f, n) => {
                const norm = (v: number[]) => {
                  const s = v[0] + v[1]
                  return `(${fmt(v[0] / s)}, ${fmt(v[1] / s)})`
                }
                return (
                  <TableRow key={n}>
                    <TableCell className="font-mono">{n + 1}</TableCell>
                    <TableCell className="font-mono">{f}</TableCell>
                    <TableCell className="font-mono text-xs">{norm(r.fb.alpha[n])}</TableCell>
                    <TableCell className="font-mono text-xs">{`(${fmt(r.fb.psi[n][0])}, ${fmt(r.fb.psi[n][1])})`}</TableCell>
                    <TableCell className="font-mono text-xs">{norm(r.fb.beta[n])}</TableCell>
                    <TableCell className="font-mono text-xs">{`(${fmt(r.fb.marginal[n][0])}, ${fmt(r.fb.marginal[n][1])})`}</TableCell>
                  </TableRow>
                )
              })}
            </TableBody>
          </Table>
        </div>
      </div>
    </FigureFrame>
  )
}
