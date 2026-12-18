# Multivariate Generalized Gaussian Distribution with Anisotropic Flatness (MVGGDAF)
The MVGGDAF repository provides MATLAB code for calculating the probability density of a *d*-dimensional, Generalized Gaussian Distribution with Anisotropic Flatness at realization vector $\boldsymbol{x}$ with mean vector $\boldsymbol{\mu}$, covariance matrix $\Sigma$, and shaping parameter vector $\boldsymbol{\beta}$. The probability density function defined in [1] is:  <br>

$$
\begin{gather}
    \tilde{p}(\boldsymbol{x}\mid \boldsymbol{\mu},\Sigma,\boldsymbol{\beta}) = \tilde{A}(\boldsymbol{\beta},2)\exp(-[(\tilde{B}(\beta_1,2)\,q_1^2)^{\beta_1} + (\tilde{B}(\beta_2,2)\,q_2^2)^{\beta_2}]).
    \\ 
    \text{where}\quad \tilde{A}(\beta,d)= \frac{\beta_1 \beta_2 [\tilde{B}(\beta_1,2)\tilde{B}(\beta_2,2)]^{\frac{1}{2}}}{\sqrt{|\Sigma|} \Gamma(\frac{1}{2\beta_1})\Gamma(\frac{1}{2\beta_2})}\quad\text{and}\quad \tilde{B}(\beta_i,d)= \frac{\Gamma(\frac{3}{2\beta_i})}{\Gamma(\frac{1}{2\beta_i})}, 
\end{gather}
$$

When $\boldsymbol{\beta} = [a, \ a]$, *mvggdaf.m* becomes *mvggd.m*, and when $a=1$, *mvggdaf.m* becomes *mvnpdf.m*. Please direct any questions to blhanson@ucsd.edu. <br><br>

## References
[1] L. Hanson, B., Zhao, M., & R. Bewley, T. (2025). An extensible framework for the probabilistic search of stochastically-moving targets characterized by generalized Gaussian distributions or  experimentally-defined regions of interest. Communications in Statistics - Theory and Methods, 1–26. https://doi.org/10.1080/03610926.2024.2439999

<img width="1618" height="439" alt="chA_fig2_mvggdaf" src="https://github.com/user-attachments/assets/fcf288fe-ac5b-46ff-b6e1-4534556c33d4" />

