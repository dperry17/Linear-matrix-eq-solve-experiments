import numpy as np
from scipy.sparse import diags, identity
from scipy.linalg import solve, block_diag
import argparse

np.random.seed(0)

def L(X, A_list, B_list):
    return sum(Ai @ X @ Bi for Ai, Bi in zip(A_list, B_list))

def T(concat_l, blk_diag, concat_r, params):
    Q_l, R_l = np.linalg.qr(concat_l)
    Q_r, R_r = np.linalg.qr(concat_r)
    U, Sigma, Vt = np.linalg.svd(R_l @ blk_diag @ R_r.T, full_matrices=False)
    if params["rank_truncate"]:
        Sigma_mask = np.extract(Sigma/Sigma[0] > params["tol_rank"], Sigma)
        j_k = min(params["max_rank"], len(Sigma_mask), np.argmax(Sigma))
        U = U[:j_k]
        Vt = Vt[:j_k]
        Sigma = Sigma[:j_k]
    Sigma = np.diag(Sigma)
    return Q_l @ U, Sigma, Q_r @ Vt.T

def T_res(C1, C2, A_list, B_list, params, X_l, Tau, X_r, sC):
    A_star = [A_i @ X_l for A_i in A_list]
    B_star = [B_i @ X_r for B_i in B_list]
    D = block_diag(np.eye(sC), *[-Tau for i in range(params['l'])])
    if params["sketching"]:
        pass
    return T(np.hstack([C1, np.concatenate(A_star, axis=1)]), D, np.hstack([C2, np.concatenate(B_star, axis=1)]), params)

def proj_solve_a(A_list, B_list, P_l, P_r, R_l, R_r, Rho):
    A_tld = [P_l.T @ A_i @ P_l for A_i in A_list]
    B_tld = [P_r.T @ B_i @ P_r for B_i in B_list]
    lhs = sum(np.kron(B_i, A_i) for A_i, B_i in zip(A_tld, B_tld)) #projected down kron
    rhs = (P_l.T @ R_l) @ Rho @ (R_r.T @ P_r)
    param_vec = np.linalg.solve(lhs, rhs.reshape(-1, order='F'))
    return param_vec.reshape(P_l.shape[1], P_r.shape[1], order='F')

def consecutive_cond(X_l_k, Tau_k, X_r_k, X_l, Tau, X_r, tol):
    X_k = X_l_k @ Tau_k @ X_r_k.T
    X = X_l @ Tau @ X_r.T
    return np.linalg.norm(X_k - X, 'fro') / np.linalg.norm(X_k, 'fro') < tol

def proj_solve_b(P_l, P_r, A_list, B_list, Z_l, Z_r, Zeta):
    A_tld = [P_l.T @ A_i @ P_l for A_i in A_list]
    B_tld = [P_r.T @ B_i @ P_r for B_i in B_list]
    lhs = sum(np.kron(B_i, A_i) for A_i, B_i in zip(A_tld, B_tld)) #projected down kron
    rhs = (P_l.T @ Z_l) @ Zeta @ (Z_r.T @ P_r)
    param_vec = np.linalg.solve(lhs, rhs.reshape(-1, order='F'))
    return param_vec.reshape(P_l.shape[1], P_r.shape[1], order='F')

def SS_CG(C, C1, C2, A_list, B_list, params):
    max_iter = params["max_iter"]
    nA = params["nA"]
    nB = params["nB"]
    sC = params['sC']
    X_l, Tau, X_r = np.zeros((nA, sC)), np.zeros((sC, sC)), np.zeros((nB, sC))
    R_l, Rho, R_r = T_res(C1, C2, A_list, B_list, params, X_l, Tau, X_r, sC)
    P_l, Gamma, P_r = R_l, Rho, R_r
    for k in range(max_iter):
        Alpha = proj_solve_a(A_list, B_list, P_l, P_r, R_l, R_r, Rho)
        X_l_k, Tau_k, X_r_k = T(np.hstack([X_l, P_l]), block_diag(Tau, Alpha), np.hstack([X_r, P_r]), params)
        if consecutive_cond(X_l_k, Tau_k, X_r_k, X_l, Tau, X_r, params['tol']):
            return X_l_k, Tau_k, X_r_k
        X_l, Tau, X_r = X_l_k, Tau_k, X_r_k
        R_l, Rho, R_r = T_res(C1, C2, A_list, B_list, params, X_l, Tau, X_r, sC)
        Z_l, Zeta, Z_r = R_l, Rho, R_r
        Beta = proj_solve_b(P_l, P_r, A_list, B_list, Z_l, Z_r, Zeta)
        P_l, Gamma, P_r = T(np.hstack([Z_l, P_l]), block_diag(Zeta, Beta), np.hstack([Z_r, P_r]), params)
    return X_l, Tau, X_r


def main(args):

    params = {}

    # ---- Dimensions (rectangular solution: nA != nB) ----
    nA = 40
    nB = 30
    sC = 4          # low rank of the right-hand side C (as in Example 9.3)
    l = 4         # number of terms

    # ---- Build DIFFERENT symmetric coefficient matrices A_i (nA x nA) and B_i (nB x nB) ----
    def sym_tridiag(n, scale, shift):
        M = diags([-1, 2, -1], [-1, 0, 1], shape=(n, n)).toarray() * scale
        M = M + shift * identity(n).toarray()
        return (M + M.T) / 2      # ensure symmetry (paper's assumption)

    A_list = [sym_tridiag(nA, 1.0 + 0.3*i, 2.0 + i) for i in range(l)]   # A_i, symmetric
    B_list = [sym_tridiag(nB, 0.5 + 0.2*i, 1.0 + i) for i in range(l)]   # B_i, symmetric
    #
    # ---- Low-rank, possibly NONsymmetric right-hand side  C = C1 @ C2.T ----
    C1 = np.random.randn(nA, sC)     # C1 in R^{nA x sC}
    C2 = np.random.randn(nB, sC)     # C2 in R^{nB x sC}  (different from C1 => nonsymmetric)
    C  = C1 @ C2.T

    params['max_iter'] = args.max_iter
    params['tol_rank'] = args.tol_rank
    params['rank_truncate'] = args.rank_truncation
    params['sketching'] = args.rank_truncation
    params['nA'] = nA
    params['nB'] = nB
    params['sC'] = sC
    params['l'] = l
    params['tol'] = args.tol

    X_l, Tau, X_r = SS_CG(C, C1, C2, A_list, B_list, params)
    X = X_l @ Tau @ X_r.T
    C_test = L(X, A_list, B_list)
    print(f"Error in solution is {np.linalg.norm(C_test - C, 'fro')/np.linalg.norm(C, 'fro')}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_iter", type=int, default=100)
    parser.add_argument("--tol_rank", type=int, default=10)
    parser.add_argument("--rank_truncation", type=bool, default=False)
    parser.add_argument("--sketching", type=bool, default=False)
    parser.add_argument("--tol", type=float, default=1e-12)
    args = parser.parse_args()
    main(args)
