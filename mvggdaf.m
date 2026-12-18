function y = mvggdaf(X, Mu, Sigma, Beta)
%MVGGDAF Multivariate Generalized Gaussian Distribution with Anisotropic
%        Flatness (GGDAF).
%   Y = MVGGDAF(X) returns the probability density of the multivariate
%   generalized Gaussian distribution with zero mean, identity covariance 
%   matrix, and unitary shaping, evaluated at each row of X.  Rows of the 
%   N-by-D matrix X correspond to observations or points, and columns 
%   correspond to variables or coordinates.  Y is an N-by-1 vector.
%
%   Y = MVGGDAF(X,MU) returns the density of the multivariate GGD with mean 
%   MU, identity covariance matrix, and unitary shaping, evaluated at each
%   row of X.  MU is a 1-by-D vector, or an N-by-D matrix, in which case 
%   the density is evaluated for each row of X with the corresponding row 
%   of MU.  MU can also be a scalar value, which MVGGDAF replicates to match 
%   the size of X.
%
%   Y = MVGGDAF(X,MU,SIGMA) returns the density of the multivariate GGD with 
%   mean MU, covariance SIGMA, and unitary shaping, evaluated at each row
%   of X.  SIGMA is a D-by-D matrix, or a D-by-D-by-N array, in which case
%   the density is evaluated for each row of X with the corresponding page
%   of SIGMA, i.e., MVGGDAF computes Y(I) using X(I,:) and SIGMA(:,:,I).
%   If the covariance matrix is diagonal, containing variances along the 
%   diagonal and zero covariances off the diagonal, SIGMA may also be
%   specified as a 1-by-D matrix or a 1-by-D-by-N array, containing 
%   just the diagonal. Pass in the empty matrix for MU to use its default 
%   value when you want to only specify SIGMA.
%
%   Y = MVGGDAF(X,MU,SIGMA,BETA) returns the density of the multivariate GGDAF 
%   with mean MU, covariance SIGMA, and shaping BETA, evaluated at each row 
%   of X. BETA is a 1-by-D vector (or D-by-1 vector), or an N-by-D matrix, in 
%   which case the density is evaluated for each row of X with the 
%   corresponding row of BETA. If all elements of BETA are equal, MVGGDAF 
%   calls MVGGD.
%
%   Example:
%
%      mu = [1 -1]; Sigma = [.9 .4; .4 .3]; Beta = [2 1]; 
%      [X1,X2] = meshgrid(linspace(-2,5,100)', linspace(-3,1,100)');
%      X = [X1(:) X2(:)];
%      y = mvggdaf(X, mu, Sigma, Beta);
%      surf(X1,X2,reshape(y,100,100));
%   
%   References:
%      L. Hanson, B., Zhao, M., & R. Bewley, T. (2025). An extensible 
%      framework for the probabilistic search of stochastically-moving 
%      targets characterized by generalized Gaussian distributions or 
%      experimentally-defined regions of interest. Communications in 
%      Statistics - Theory and Methods, 1–26. https://doi.org/10.1080/03610926.2024.2439999
%
% Copyright 2026 by Benjamin L. Hanson, published under BSD 2-Clause License.

if nargin < 1
    error('mvggdaf:TooFewInputs', 'At least one input argument X is required.');
elseif ~ismatrix(X)
    error('mvggdaf:InvalidData', 'X must be a 2-D matrix.');
end

% Get size of data. Column vectors provisionally interpreted as multiple scalar data.
[n, d] = size(X);
if d < 1
    error('mvggdaf:TooFewDimensions', 'X must have at least one column.');
elseif d > 3
    error('mvggdaf:TooManyDimensions', 'MVGGDAF only supports dimensions d <= 3.');
end

% Handle default/isotropic Beta early by delegating to mvggd
if nargin < 4 || isempty(Beta)
    if nargin < 2, Mu = []; end
    if nargin < 3, Sigma = []; end
    y = mvggd(X, Mu, Sigma, 1);
    return;
elseif isvector(Beta) && numel(Beta) == d
    Beta = reshape(Beta, 1, d);
    if all(Beta == Beta(1))
        y = mvggd(X, Mu, Sigma, Beta(1));
        return;
    end
elseif ismatrix(Beta)
    [n3, d3] = size(Beta);
    if d3 ~= d
        error('mvggdaf:ColSizeMismatch', 'BETA must have the same number of columns as X.');
    elseif (n3 ~= n) && (n3 ~= 1)
        error('mvggdaf:RowSizeMismatch', 'BETA must have either 1 row or the same number of rows as X.');
    end
    if all(Beta == Beta(:,1), 'all')
        y = mvggd(X, Mu, Sigma, Beta(1,1));
        return;
    end
else
    error('mvggdaf:BadBeta', 'BETA must be a vector of length D or an N-by-D matrix.');
end

if any(Beta <= 0, 'all') || any(isnan(Beta), 'all') || any(isinf(Beta), 'all')
    error('mvggdaf:BadBeta', 'All elements of BETA must be finite positive numbers.');
end

% Assume zero mean, data are already centered
if nargin < 2 || isempty(Mu)
    X0 = X;
elseif isscalar(Mu)
    X0 = X - Mu;
elseif ismatrix(Mu)
    [n2, d2] = size(Mu);
    if d2 ~= d
        error('mvggdaf:ColSizeMismatch', 'MU must have the same number of columns as X.');
    elseif (n2 == 1) || (n2 == n)
        X0 = X - Mu;
    elseif n == 1
        n = n2;
        X0 = X - Mu;
    else
        error('mvggdaf:RowSizeMismatch', 'MU must have either 1 row or the same number of rows as X.');
    end
else
    error('mvggdaf:BadMu', 'MU must be a scalar, a 1-by-D vector, or an N-by-D matrix.');
end

% Replicate Beta if a single row was provided for multiple observations
if size(Beta, 1) == 1 && n > 1
    Beta = repmat(Beta, n, 1);
end

% Compute transformed coordinates q = L * S' * (x - mu) and sqrt(det(Sigma))
% Assume identity covariance
if nargin < 3 || isempty(Sigma)
    Sigma = eye(d);
    q = X0;
    sqrtDetSigma = 1;

% Single covariance matrix
elseif ismatrix(Sigma)
    sz = size(Sigma);
    if sz(1) == 1 && sz(2) > 1
        sz(1) = sz(2);
        Sigma = diag(Sigma);
    end
    if sz(1) ~= sz(2)
        error('mvggdaf:BadCovariance', 'SIGMA must be a square matrix or a 1-by-D diagonal vector.');
    elseif ~isequal(sz, [d d])
        error('mvggdaf:CovSizeMismatch', 'SIGMA must be a D-by-D matrix matching the columns of X.');
    end
    [S, Lambda] = eig(Sigma);
    eigvals = diag(Lambda);
    if any(eigvals <= 0)
        error('mvggdaf:BadMatrixSigma', 'SIGMA must be symmetric positive definite.');
    end
    sigmaVec = sqrt(eigvals)';          % 1-by-d
    L = diag(1 ./ sigmaVec);
    q = (X0 * S) * L;                   % rows are q_i^T = (L * S' * (x_i - mu))'
    sqrtDetSigma = prod(sigmaVec);

% Multiple covariance matrices
elseif ndims(Sigma) == 3
    sz = size(Sigma);
    if sz(1) == 1 && sz(2) > 1
        sz(1) = sz(2);
        Sigma = reshape(Sigma, sz(2), sz(3))';
        sigmaIsDiag = true;
    else
        sigmaIsDiag = false;
    end
    if n == 1
        n = sz(3);
        X0 = repmat(X0, n, 1);
        if size(Beta, 1) == 1
            Beta = repmat(Beta, n, 1);
        end
    end
    if sz(1) ~= sz(2)
        error('mvggdaf:BadCovarianceMultiple', 'Each page of SIGMA must be a square matrix.');
    elseif (sz(1) ~= d) || (sz(2) ~= d)
        error('mvggdaf:CovSizeMismatchMultiple', 'Each page of SIGMA must be D-by-D matching the columns of X.');
    elseif sz(3) ~= n
        error('mvggdaf:CovSizeMismatchPages', 'The number of pages in SIGMA must match the number of rows in X.');
    end

    q = zeros(n, d, 'like', internal.stats.dominantType(X0, Sigma));
    sqrtDetSigma = zeros(n, 1, 'like', internal.stats.dominantType(X0, Sigma));
    for i = 1:n
        if sigmaIsDiag
            eigvals = Sigma(i, :);
            if any(eigvals <= 0)
                error('mvggdaf:BadDiagSigma', 'All diagonal entries of SIGMA must be strictly positive.');
            end
            sigmaVec = sqrt(eigvals);
            q(i, :) = X0(i, :) ./ sigmaVec;
        else
            [S, Lambda] = eig(Sigma(:, :, i));
            eigvals = diag(Lambda);
            if any(eigvals <= 0)
                error('mvggdaf:BadMatrixSigmaMultiple', 'Each page of SIGMA must be symmetric positive definite.');
            end
            sigmaVec = sqrt(eigvals)';
            L = diag(1 ./ sigmaVec);
            q(i, :) = (X0(i, :) * S) * L;
        end
        sqrtDetSigma(i) = prod(sigmaVec);
    end
else
    error('mvggdaf:BadCovariance', 'SIGMA must be a 2-D matrix or a 3-D array.');
end

% Compute anisotropic scaling B_tilde, normalization A_tilde, and density y
switch d
    case 2
        % 2D GGDAF (c = 0 case):
        %   B_tilde(beta_i, 2) = Gamma(3/(2*beta_i)) / Gamma(1/(2*beta_i))
        %   A_tilde(beta, 2)   = prod_{i=1}^2 [ beta_i * B_tilde(beta_i, 2)^(1/2) / (sigma_i * Gamma(1/(2*beta_i))) ]
        gamma1 = gamma(1 ./ (2 .* Beta));
        gamma3 = gamma(3 ./ (2 .* Beta));
        B_tilde = gamma3 ./ gamma1;
        A_tilde = prod((Beta .* sqrt(B_tilde)) ./ gamma1, 2) ./ sqrtDetSigma;

        yBeforeNaNCheck = A_tilde .* exp(-sum((B_tilde .* (q.^2)).^Beta, 2));

    case 3
        % 3D GGDAF (anisotropic cases):
        %   B_iso(b, m) = gamma((m+2)/(2*b)) / (m * gamma(m/(2*b)))
        %   A_iso(b, m) = (B_iso/pi)^(m/2) * (gamma(m/2) * b) / gamma(m/(2*b))
        B_iso = @(b, m) gamma((m + 2) ./ (2 .* b)) ./ (m .* gamma(m ./ (2 .* b)));
        A_iso = @(b, m, Bm) ((Bm ./ pi).^(m / 2)) .* (gamma(m / 2) .* b) ./ gamma(m ./ (2 .* b));

        yBeforeNaNCheck = zeros(n, 1, 'like', internal.stats.dominantType(q, Beta));

        % Identify the two anisotropic row types:
        %   1) Pairwise distinct: b1 ~= b2, b2 ~= b3, b1 ~= b3
        b1 = Beta(:, 1); b2 = Beta(:, 2); b3 = Beta(:, 3);
        eq12 = (b1 == b2);
        eq13 = (b1 == b3);
        eq23 = (b2 == b3);

        distinctRows = ~eq12 & ~eq13 & ~eq23;
        if any(distinctRows)
            Bd = Beta(distinctRows, :);
            qd = q(distinctRows, :);
            sd = sqrtDetSigma;
            if numel(sd) > 1, sd = sd(distinctRows); end

            B1 = B_iso(Bd, 1);
            A1 = prod(A_iso(Bd, 1, B1), 2) ./ sd;
            yBeforeNaNCheck(distinctRows) = A1 .* exp(-sum((B1 .* (qd.^2)).^Bd, 2));
        end

        %   2) Exactly one pair equal: beta_i ~= beta_j == beta_k
        pairSpecs = [ ...
            1, 2, 3;  % b2 == b3 ~= b1
            2, 1, 3;  % b1 == b3 ~= b2
            3, 1, 2   % b1 == b2 ~= b3
        ];
        pairMasks = { ...
            eq23 & ~eq12, ...
            eq13 & ~eq12, ...
            eq12 & ~eq23  ...
        };

        for p = 1:3
            mask = pairMasks{p};
            if ~any(mask), continue; end

            idx_i = pairSpecs(p, 1);
            idx_j = pairSpecs(p, 2);
            idx_k = pairSpecs(p, 3);

            bi = Beta(mask, idx_i);
            bj = Beta(mask, idx_j);  % equals bk
            qi2 = q(mask, idx_i).^2;
            qj2 = q(mask, idx_j).^2;
            qk2 = q(mask, idx_k).^2;
            sd = sqrtDetSigma;
            if numel(sd) > 1, sd = sd(mask); end

            Bi = B_iso(bi, 1);
            Bj = B_iso(bj, 2);
            A_tilde = (A_iso(bi, 1, Bi) .* A_iso(bj, 2, Bj)) ./ sd;

            % Main diagonal terms
            exponent = (Bi .* qi2).^bi + (Bj .* qj2).^bj + (Bj .* qk2).^bj;

            % Binomial cross-terms for the equal pair (j, k)
            crossTerm = zeros(size(bi), 'like', exponent);
            uniqueBj = unique(bj);
            for u = 1:numel(uniqueBj)
                bu = uniqueBj(u);
                if bu >= 2 && bu == floor(bu)
                    uMask = (bj == bu);
                    cSum = zeros(nnz(uMask), 1, 'like', exponent);
                    for m = 1:(bu - 1)
                        cSum = cSum + nchoosek(bu, m) .* (qj2(uMask).^(bu - m)) .* (qk2(uMask).^m);
                    end
                    crossTerm(uMask) = (Bj(uMask).^bu) .* cSum;
                end
            end

            yBeforeNaNCheck(mask) = A_tilde .* exp(-(exponent + crossTerm));
        end

    otherwise
        error('mvggdaf:UnsupportedDimension', 'Unsupported dimension d = %d. Expected d = 2 or d = 3.', d);
end

% Handle isotropic rows in a mixed N-by-D Beta matrix by overwriting with mvggd
isoRows = all(Beta == Beta(:,1), 2);
if any(isoRows)
    idx = find(isoRows);
    for k = 1:numel(idx)
        r = idx(k);
        if ndims(Sigma) == 3
            Sk = Sigma(:,:,r);
        else
            Sk = Sigma;
        end
        if isempty(Mu)
            Mk = zeros(1, d);
        elseif size(Mu, 1) == 1
            Mk = Mu;
        else
            Mk = Mu(r, :);
        end
        yBeforeNaNCheck(r) = mvggd(X(r,:), Mk, Sk, Beta(r,1));
    end
end

% Special case correction: X or Mu contain Inf, but not both
nanInY = isnan(yBeforeNaNCheck);
if any(nanInY)
    infInXRow = any(isinf(X), 2);
    nanInXRow = any(isnan(X), 2);
    switch nargin
        case 1
            yBeforeNaNCheck(infInXRow & ~nanInXRow) = 0;
            y = yBeforeNaNCheck;
        case 2
            y = adjustSolutionGivenMu(yBeforeNaNCheck, Mu, infInXRow, nanInXRow);
        case {3, 4}
            if ~any(isinf(Sigma), 'all') && ~any(isnan(Sigma), 'all')
                y = adjustSolutionGivenMu(yBeforeNaNCheck, Mu, infInXRow, nanInXRow);
            else
                y = yBeforeNaNCheck;
            end
        otherwise
            y = yBeforeNaNCheck;
    end
else
    y = yBeforeNaNCheck;
end
end

% Checks Mu for Inf and NaN, also considers X and updates solution if needed
function y = adjustSolutionGivenMu(y, Mu, infInXRow, nanInXRow)
    infInMuRow = any(isinf(Mu), 2);
    nanInMuRow = any(isnan(Mu), 2);
    y(xor(infInXRow, infInMuRow) & ~nanInXRow & ~nanInMuRow) = 0;
end