import { FigureFrame, useParams, Choice } from 'omai-render/react'
import { factor, link, variable } from '@/components/diagram/components'
import { Diagram } from '@/components/diagram/Diagram'
import type { DiagramSpec } from '@/components/diagram/types'

type Target = 'x1' | 'x2'

/**
 * The bivariate Gaussian as a factor graph: unary factors φ₁, φ₂ and the pair factor ψ₁₂. Choosing a variable outlines
 * the factors that touch it, whose product is its full conditional, and shades its Markov blanket, the other variable.
 */
function spec(target: Target): DiagramSpec {
  const mine = target === 'x1' ? ['phi1', 'psi', 'x1'] : ['psi', 'phi2', 'x2']
  return {
    unit: 46,
    nodes: [
      factor('phi1', 0, 0, '$\\phi_1$', 'n'),
      factor('phi2', 4, 0, '$\\phi_2$', 'n'),
      variable('x1', 0, 1.8, '$x_1$', { filled: target === 'x2' }),
      factor('psi', 2, 1.8, '$\\psi_{12}$', 's'),
      variable('x2', 4, 1.8, '$x_2$', { filled: target === 'x1' }),
    ],
    edges: [link('phi1', 'x1', false), link('phi2', 'x2', false), link('x1', 'psi', false), link('psi', 'x2', false)],
    groups: [{ id: 'conditional', around: mine, pad: 0.6, dashed: true, tone: 2, label: 'full conditional' }],
  }
}

export function GibbsFactorGraph() {
  const { values, set } = useParams({ target: 'x1' as Target })
  const target = values.target
  const other = target === 'x1' ? '$x_2$' : '$x_1$'
  const chosen = target === 'x1' ? '$x_1$' : '$x_2$'
  return (
    <FigureFrame
      width="fill"
      height="auto"
      exportFormats={[]}
      title="The bivariate Gaussian as a factor graph"
      controls={
        <Choice
          label="full conditional of"
          value={target}
          options={[
            { value: 'x1', label: '$x_1$' },
            { value: 'x2', label: '$x_2$' },
          ]}
          onChange={(v) => set({ target: v })}
        />
      }
      caption={`The joint density is $\\phi_1(x_1)\\,\\phi_2(x_2)\\,\\psi_{12}(x_1, x_2)$: one factor for each diagonal entry of the precision matrix and one for the off-diagonal entry. The dashed green outline holds the factors that touch ${chosen}; their product is the full conditional of ${chosen}, because every other factor is constant in ${chosen}. The shaded variable, ${other}, is ${chosen}'s Markov blanket: the only variable the conditional depends on.`}
    >
      <Diagram
        spec={spec(target)}
        ariaLabel="Factor graph with variables x1 and x2, unary factors phi1 and phi2, and a pair factor psi12 between them"
      />
    </FigureFrame>
  )
}
