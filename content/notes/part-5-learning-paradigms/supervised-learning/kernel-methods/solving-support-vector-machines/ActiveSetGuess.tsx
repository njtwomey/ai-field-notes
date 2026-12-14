import { useCallback, useMemo } from 'react'
import { cartesian } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, ResponsiveChart, useParams, useTokens, Choice } from 'omai-render/react'
import { Button } from '@/components/ui/button'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { BOX, exact, slackLayers, svmLayers } from './plot'
import { C0, X, Y, activeSet, type Status } from './solver'

const OPTIONS = [
  { value: 'zero', label: 'α = 0' },
  { value: 'free', label: 'free' },
  { value: 'bound', label: 'α = C' },
] as const satisfies readonly { value: Status; label: string }[]

/** The wrong guess worked in the text: x₂ on the margin rather than inside it. */
const START: Status[] = ['zero', 'free', 'free', 'bound', 'zero', 'free']
const RIGHT: Status[] = ['zero', 'bound', 'free', 'bound', 'zero', 'free']

type Key = 'x1' | 'x2' | 'x3' | 'x4' | 'x5' | 'x6'
const KEYS: Key[] = ['x1', 'x2', 'x3', 'x4', 'x5', 'x6']
const record = (guesses: Status[]) => Object.fromEntries(KEYS.map((k, t) => [k, guesses[t]])) as Record<Key, Status>

/** Guess each point's status, solve the linear KKT equations that the guess implies, and check the rest. */
export function ActiveSetGuess() {
  const t = useTokens()
  const { values, set } = useParams<Record<Key, Status>>(record(START))
  const status: Status[] = useMemo(() => KEYS.map((k) => values[k]), [values])
  const r = useMemo(() => activeSet(X, Y, C0, status), [status])
  const failed = r.ok ? r.checks.filter((c) => !c.holds).length : null

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        r.ok ? [...svmLayers(X, Y, r.w, r.b, t), ...slackLayers(X, Y, r.w, r.b, t)] : svmLayers(X, Y, [0, 0], 0, t),
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x₁', limits: BOX.x },
          y: { label: 'x₂', limits: BOX.y },
        },
      ),
    [r, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Guess the active set, then check it"
      caption="Each point is guessed to be at $\alpha = 0$, free (on the margin) or at $\alpha = C$, with $C = 1/2$. The guess turns the KKT conditions into linear equations: $y_i f(\xvec_i) = 1$ for each free point and $\sum_i \alpha_i y_i = 0$. Their solution gives $\alphavec$, $\wvec$ and $b$. The guess is right only if the conditions it did not impose also hold: $y f \ge 1$ where $\alpha = 0$, $y f \le 1$ where $\alpha = C$, and $0 \le \alpha \le C$ for the free points. The figure starts from the wrong guess worked in the text."
      controls={
        <>
          {KEYS.map((k, s) => (
            <Choice
              key={k}
              label={`x${s + 1} (y = ${Y[s] > 0 ? '+1' : '−1'})`}
              value={values[k]}
              options={OPTIONS}
              onChange={(v) => set({ [k]: v })}
            />
          ))}
          <Button variant="outline" size="sm" onClick={() => set(record(START))}>
            Wrong guess
          </Button>
          <Button variant="outline" size="sm" onClick={() => set(record(RIGHT))}>
            Right guess
          </Button>
        </>
      }
      readouts={
        r.ok
          ? [
              { label: 'w', value: `(${exact(r.w[0])}, ${exact(r.w[1])})` },
              { label: 'b', value: exact(r.b) },
              {
                label: 'verdict',
                value: failed === 0 ? 'every KKT condition holds: this is the solution' : `${failed} condition(s) fail`,
              },
            ]
          : [{ label: 'verdict', value: r.reason }]
      }
    >
      <div className="flex flex-col gap-4">
        <div className="mx-auto w-full max-w-lg" role="img" aria-label="The boundary implied by the guessed active set">
          <ResponsiveChart aspect={1.25} build={build} />
        </div>
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>point</TableHead>
              <TableHead>guess</TableHead>
              <TableHead className="text-right">α</TableHead>
              <TableHead className="text-right">y f(x)</TableHead>
              <TableHead>check</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {X.map((_, s) => (
              <TableRow key={s}>
                <TableCell className="py-1 font-mono text-xs">x{s + 1}</TableCell>
                <TableCell className="py-1 text-xs">{OPTIONS.find((o) => o.value === status[s])!.label}</TableCell>
                <TableCell className="py-1 text-right font-mono text-xs tabular-nums">
                  {r.ok ? exact(r.alpha[s]) : '–'}
                </TableCell>
                <TableCell className="py-1 text-right font-mono text-xs tabular-nums">
                  {r.ok ? exact(r.margin[s]) : '–'}
                </TableCell>
                <TableCell className={r.ok && !r.checks[s].holds ? 'py-1 text-xs text-destructive' : 'py-1 text-xs'}>
                  {r.ok ? `${r.checks[s].requirement} ${r.checks[s].holds ? '✓' : '✗'}` : ''}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>
    </FigureFrame>
  )
}
