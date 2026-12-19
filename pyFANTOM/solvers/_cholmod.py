# scikit-sparse 0.5 changed the CHOLMOD interface: cho_factor() replaces
# cholesky(), factorize() replaces cholesky_inplace(), and the factor is no
# longer callable. These wrappers work with both the old and new versions.
try:
    from sksparse.cholmod import cho_factor
except ImportError:  # scikit-sparse < 0.5
    from sksparse.cholmod import cholesky

    def cholmod_factorize(A, beta=0.0):
        return cholesky(A, beta=beta)

    def cholmod_refactorize(factor, A, beta=0.0):
        factor.cholesky_inplace(A, beta=beta)

    def cholmod_solve(factor, b):
        return factor(b)
else:
    def cholmod_factorize(A, beta=0.0):
        return cho_factor(A, beta=beta)

    def cholmod_refactorize(factor, A, beta=0.0):
        factor.factorize(A, beta=beta)

    def cholmod_solve(factor, b):
        return factor.solve(b)
