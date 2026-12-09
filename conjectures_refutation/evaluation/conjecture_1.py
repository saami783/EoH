import sys
import networkx as nx
from fractions import Fraction


def verify_conjecture_1(g6_string):
    # Nettoyage de la chaîne d'entrée
    g6_string = g6_string.strip()
    G = nx.from_graph6_bytes(g6_string.encode('ascii'))

    if not nx.is_connected(G):
        print("Graphe déconnecté : Conjecture non applicable.")
        return False

    n = G.number_of_nodes()
    m = G.number_of_edges()

    # Calcul exact de la densité : d = 2m / (n * (n - 1))
    if n > 1:
        d = Fraction(2 * m, n * (n - 1))
    else:
        d = Fraction(0)

    rad = Fraction(nx.radius(G))

    # Calcul exact du membre de droite (RHS)
    t0 = Fraction(65, 98)
    t1 = Fraction(18, 29) * rad
    t2 = Fraction(17, 53) * (rad ** 2)
    t3 = Fraction(1, 28) * (rad ** 3)

    rhs = t0 + t1 - t2 + t3

    is_refuted = d > rhs

    print(f"LHS (Densité d) : {d} (~{float(d):.6f})")
    print(f"RHS (Formule)   : {rhs} (~{float(rhs):.6f})")
    print(f"Réfuté          : {is_refuted}")

    return is_refuted


if __name__ == "__main__":
    verify_conjecture_1("IhCGGC@_G")
    verify_conjecture_1("KbKw?Ca?C?_I")
    verify_conjecture_1("IM?HOA@@O")
    verify_conjecture_1("KhC?GY??g@_F")
    verify_conjecture_1("Ig?goA@CO")
