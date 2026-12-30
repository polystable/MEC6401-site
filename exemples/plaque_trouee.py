"""Plaque percée d'un trou circulaire, en traction : éléments finis en contraintes planes.

MEC6401 – Devoir 1. Seuls NumPy et SciPy sont nécessaires.

La plaque a une largeur W, une longueur L et un trou de diamètre d en son centre. Elle est
tirée dans la direction x par une contrainte uniforme S sur ses extrémités. Par symétrie, on ne
maille qu'un quart de la plaque, avec des éléments quadrilatéraux à 9 noeuds (Q9).

Utilisation :
    from plaque_trouee import plaque
    r = plaque(d=10e-3, W=50e-3, L=200e-3)
    r["K_brut"]            # contrainte maximale / contrainte loin du trou
    r["theta"], r["s_tt"]  # contrainte circonférentielle au bord du trou (S = 1 par défaut)
    r["y"], r["s_xx"]      # contrainte s_xx dans la section x = 0, du trou au bord libre
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

# Noeuds de l'élément de référence, dans l'ordre (xi, eta) = (-1, 0, 1) x (-1, 0, 1)
_n1 = np.array([-1.0, 0.0, 1.0])


def _forme(xi, eta):
    """Fonctions de forme Q9 et leurs dérivées par rapport à xi et eta."""
    def l(t):
        return np.array([t * (t - 1) / 2, 1 - t**2, t * (t + 1) / 2])

    def dl(t):
        return np.array([t - 0.5, -2 * t, t + 0.5])
    N = np.outer(l(xi), l(eta)).ravel()
    dN = np.array([np.outer(dl(xi), l(eta)).ravel(), np.outer(l(xi), dl(eta)).ravel()])
    return N, dN


def _grille(carte, n1, n2):
    """Maille un carré [0, 1]² par n1 x n2 éléments Q9, puis applique la fonction `carte`."""
    s, t = np.meshgrid(np.linspace(0, 1, 2 * n1 + 1), np.linspace(0, 1, 2 * n2 + 1),
                       indexing="ij")
    X = np.stack(carte(s.ravel(), t.ravel()), axis=1)
    num = np.arange(X.shape[0]).reshape(2 * n1 + 1, 2 * n2 + 1)
    el = [num[2*i:2*i+3, 2*j:2*j+3].ravel() for i in range(n1) for j in range(n2)]
    return X, np.array(el)


def maillage(d, W, L, n=8):
    """Quart de plaque : deux blocs autour du trou, puis un bloc rectangulaire jusqu'à x = L/2."""
    a, w = d / 2, W / 2
    c = min(w, L / 2)                                   # demi-longueur de la zone du trou
    nr = max(n, int(np.ceil(n * np.log(w / a) / 1.2)))  # éléments dans la direction radiale
    q = w / a

    def rayon(s):                                       # progression géométrique depuis le trou
        return (q**s - 1) / (q - 1)

    def bloc(p_ext, th0, th1):
        def carte(s, t):
            th = th0 + (th1 - th0) * t
            xi, yi = a * np.cos(th), a * np.sin(th)
            xe, ye = p_ext(t)
            f = rayon(s)
            return xi + f * (xe - xi), yi + f * (ye - yi)
        return carte
    coin = np.arctan2(w, c)
    blocs = [_grille(bloc(lambda t: (c + 0 * t, w * t), 0, coin), nr, n),
             _grille(bloc(lambda t: (c * (1 - t), w + 0 * t), coin, np.pi / 2), nr, n)]
    if L / 2 > c * (1 + 1e-9):
        nl = max(2, int(np.ceil(n * (L / 2 - c) / w / 2)))
        blocs.append(_grille(lambda s, t: (c + (L / 2 - c) * s, w * t), nl, n))
    X, el, k = [], [], 0
    for Xb, eb in blocs:
        X.append(Xb); el.append(eb + k); k += len(Xb)
    X, el = np.vstack(X), np.vstack(el)
    # fusion des noeuds communs à deux blocs
    _, i, inv = np.unique(np.round(X / a, 7), axis=0, return_index=True, return_inverse=True)
    return X[i], inv.ravel()[el]


def plaque(d, W, L, E=70e9, nu=0.33, S=1.0, n=16):
    """Résout le problème et renvoie les contraintes utiles. `n` règle la finesse du maillage."""
    X, el = maillage(d, W, L, n)
    C = E / (1 - nu**2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])

    def matrice_B(xi, eta):
        """Matrice B (déformations = B u) et jacobien, pour tous les éléments à la fois."""
        _, dN = _forme(xi, eta)
        J = np.einsum("an,eni->eai", dN, X[el])
        g = np.einsum("eia,an->ein", np.linalg.inv(J), dN)       # gradients dans (x, y)
        B = np.zeros((len(el), 3, 18))
        B[:, 0, 0::2] = g[:, 0]; B[:, 1, 1::2] = g[:, 1]
        B[:, 2, 0::2] = g[:, 1]; B[:, 2, 1::2] = g[:, 0]
        return B, np.linalg.det(J)

    # Rigidité, 3 x 3 points de Gauss
    pg, wg = np.polynomial.legendre.leggauss(3)
    Ke = np.zeros((len(el), 18, 18))
    for xi, w1 in zip(pg, wg):
        for eta, w2 in zip(pg, wg):
            B, dJ = matrice_B(xi, eta)
            Ke += np.einsum("eki,kl,elj,e->eij", B, C, B, w1 * w2 * np.abs(dJ), optimize=True)
    ddl = np.stack([2 * el, 2 * el + 1], axis=2).reshape(len(el), 18)
    lig, col = np.repeat(ddl, 18, axis=1).ravel(), np.tile(ddl, (1, 18)).ravel()
    K = coo_matrix((Ke.ravel(), (lig, col)), shape=(2 * len(X),) * 2).tocsr()

    # Traction S sur x = L/2 (règle de Simpson, exacte pour une arête quadratique)
    F = np.zeros(2 * len(X))
    bord = np.where(np.abs(X[:, 0] - L / 2) < 1e-6 * d)[0]
    bord = bord[np.argsort(X[bord, 1])]
    for i, j, k in zip(bord[0:-2:2], bord[1:-1:2], bord[2::2]):
        F[2 * np.array([i, j, k])] += S * (X[k, 1] - X[i, 1]) * np.array([1, 4, 1]) / 6

    # Symétries : u_x = 0 sur x = 0 et u_y = 0 sur y = 0
    tol = 1e-6 * d
    bloque = np.r_[2 * np.where(np.abs(X[:, 0]) < tol)[0], 2 * np.where(np.abs(X[:, 1]) < tol)[0] + 1]
    libre = np.setdiff1d(np.arange(2 * len(X)), bloque)
    u = np.zeros(2 * len(X))
    u[libre] = spsolve(K[libre][:, libre], F[libre])

    # Contraintes aux noeuds : valeurs de chaque élément, puis moyenne
    sig, nb = np.zeros((len(X), 3)), np.zeros(len(X))
    for k, (xi, eta) in enumerate((x, y) for x in _n1 for y in _n1):
        B, _ = matrice_B(xi, eta)
        np.add.at(sig, el[:, k], np.einsum("kl,elj,ej->ek", C, B, u[ddl]))
        np.add.at(nb, el[:, k], 1)
    sig /= nb[:, None]

    r, th = np.hypot(*X.T), np.arctan2(X[:, 1], X[:, 0])
    trou = np.where(np.abs(r - d / 2) < tol)[0]
    trou = trou[np.argsort(th[trou])]
    c, s = np.cos(th[trou]), np.sin(th[trou])
    s_tt = sig[trou, 0] * s**2 + sig[trou, 1] * c**2 - 2 * sig[trou, 2] * s * c
    lig = np.where(np.abs(X[:, 0]) < tol)[0]
    lig = lig[np.argsort(X[lig, 1])]
    return dict(theta=th[trou], s_tt=s_tt, y=X[lig, 1], s_xx=sig[lig, 0],
                K_brut=s_tt.max() / S, X=X, elements=el, u=u.reshape(-1, 2), contraintes=sig)


if __name__ == "__main__":
    r = plaque(d=10e-3, W=50e-3, L=200e-3)
    print(f"{len(r['X'])} noeuds, contrainte maximale = {r['K_brut']:.3f} S")
