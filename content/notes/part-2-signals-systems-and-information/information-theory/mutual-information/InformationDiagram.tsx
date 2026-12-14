import { useCallback, useMemo } from 'react'
import { cartesian, type Curve, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { entropy as entropyOf } from 'omai-engine/information'
import { item } from 'omai-engine/tensor'

const entropy = (ps: number[]) => item(entropyOf(ps, { base: 2 }))

/** Closed outline of the bar [x0, x1] at height row, drawn as a rectangle 0.6 tall. */
function bar(name: string, x0: number, x1: number, row: number, colour: string): Curve {
  const [y0, y1] = [row - 0.3, row + 0.3]
  return { name, x: [x0, x1, x1, x0, x0], y: [y0, y0, y1, y1, y0], colour }
}

/**
 * The information diagram for two binary variables. X ~ Bern(a); Y given X is Bern(b) or Bern(c). Every quantity is
 * a length along the same axis in bits, so the identities between them read off as sums of lengths.
 */
export function InformationDiagram() {
  const { values, set } = useParams({ a: 0.25, b: 1 / 3, c: 1 })
  const tokens = useTokens()

  const r = useMemo(() => {
    // Joint table p(x, y) for x, y ∈ {0, 1}.
    const joint = [
      [(1 - values.a) * (1 - values.b), (1 - values.a) * values.b],
      [values.a * (1 - values.c), values.a * values.c],
    ]
    const px = [joint[0][0] + joint[0][1], joint[1][0] + joint[1][1]]
    const py = [joint[0][0] + joint[1][0], joint[0][1] + joint[1][1]]
    const hx = entropy(px)
    const hy = entropy(py)
    const hxy = entropy(joint.flat())
    return { joint, hx, hy, hxy, hxGivenY: hxy - hy, hyGivenX: hxy - hx, mi: hx + hy - hxy }
  }, [values.a, values.b, values.c])

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            bar('H(X, Y)', 0, r.hxy, 4, tokens.tab3),
            bar('H(X)', 0, r.hx, 3, tokens.tab4),
            bar('H(Y)', r.hxGivenY, r.hxy, 2, tokens.tab5),
            bar('H(X | Y)', 0, r.hxGivenY, 1, tokens.tab0),
            bar('I(X; Y)', r.hxGivenY, r.hx, 1, tokens.tab1),
            bar('H(Y | X)', r.hx, r.hxy, 1, tokens.tab2),
          ]),
        ],
        { figure: fig, x: { label: 'bits', limits: [0, 2] }, y: { limits: [0.4, 4.6] } },
      ),
    [r, tokens],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The information diagram"
      caption="$X$ is a coin with $P(X = 1) = a$. Given $X = 0$, $Y$ is a coin with $P(Y = 1) = b$; given $X = 1$, with $P(Y = 1) = c$. Each bar is a quantity in bits, laid on one axis. The bottom row splits the joint entropy $H(X, Y)$ into what only $X$ carries, what the two share, and what only $Y$ carries. $H(X)$ spans the first two pieces and $H(Y)$ the last two, so $I(X; Y) = H(X) + H(Y) - H(X, Y)$. Set $b = c$ to make $X$ and $Y$ independent: the shared piece vanishes."
      controls={
        <>
          <NumberField
            label="a = P(X = 1)"
            value={values.a}
            onChange={(v) => set({ a: v })}
            min={0.01}
            max={0.99}
            step={0.01}
          />
          <NumberField
            label="b = P(Y = 1 | X = 0)"
            value={values.b}
            onChange={(v) => set({ b: v })}
            min={0}
            max={1}
            step={0.01}
          />
          <NumberField
            label="c = P(Y = 1 | X = 1)"
            value={values.c}
            onChange={(v) => set({ c: v })}
            min={0}
            max={1}
            step={0.01}
          />
        </>
      }
      readouts={[
        {
          label: 'p(x, y)',
          value: `[${r.joint.map((row) => row.map((v) => formatNumber(v)).join(', ')).join(' | ')}]`,
        },
        { label: 'H(X)', value: formatNumber(r.hx) },
        { label: 'H(Y)', value: formatNumber(r.hy) },
        { label: 'H(X, Y)', value: formatNumber(r.hxy) },
        { label: 'H(X | Y)', value: formatNumber(r.hxGivenY) },
        { label: 'H(Y | X)', value: formatNumber(r.hyGivenX) },
        { label: 'I(X; Y)', value: formatNumber(r.mi) },
      ]}
    >
      <ResponsiveChart aspect={2.4} narrowAspect={1.5} build={build} />
    </FigureFrame>
  )
}
