import { useMemo } from 'react'
import { FigureFrame, Readouts } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { CoefficientPathExplorer } from '../_shared/CoefficientPathExplorer'
import { ridgePathData } from '../_shared/diabetes'

/** Ridge coefficients on the diabetes data against λ, from the engine's `ridgePath`. */
export function RidgePaths() {
  const data = useMemo(() => ridgePathData(), [])
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Ridge shrinks every coefficient, none to zero"
      caption="Coefficients of a ridge fit to the diabetes data (ten standardised features, 442 patients) as $\lambda$ grows from left to right. Drag the $\lambda$ line or use the slider. Every coefficient shrinks smoothly towards zero and reaches it only as $\lambda \to \infty$. The correlated pair s1 and s2, which OLS fits with large coefficients of opposite sign (−37.7 and +22.7), is tamed quickly: at $\lambda = 100$ both are small and negative. The effective degrees of freedom fall from 10 (OLS) towards 0."
    >
      <CoefficientPathExplorer path={data.path} symbol="\lambda" ols={data.ols} start={100}>
        {(i) => <Readouts items={[{ label: 'effective degrees of freedom', value: formatNumber(data.dof[i]) }]} />}
      </CoefficientPathExplorer>
    </FigureFrame>
  )
}
