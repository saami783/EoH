i = 0

# 1 à 14 -> connexes
# 15 à 25 -> tree
# 26 à 67 -> planaires
# 68 à 89 biparties
# 90 à 102 -> sans_griffes

for i in range(1, 103):
    if 1 <= i <= 14:
        with open(f"verification_conjecture_{i}.py", "w", encoding="utf-8") as f:
            f.write(f"def verif_conjecture_{i}(G): \n")
            f.write("   import networkx as nx\n")
            f.write(f"  from conjectures_refutation.input.connexes.conjecture_{i} import conjecture_{i}\n")
            f.write(f"  score = conjecture_{i}(G)")
    elif 15 <= i <= 25:
        with open(f"verification_conjecture_{i}.py", "w", encoding="utf-8") as f:
            f.write(f"def verif_conjecture_{i}(G): \n")
            f.write("   import networkx as nx\n")
            f.write(f"  from conjectures_refutation.input.tree.conjecture_{i} import conjecture_{i}\n")
            f.write("   ...")
    elif 26 <= i <= 67:
        with open(f"verification_conjecture_{i}.py", "w", encoding="utf-8") as f:
            f.write(f"def verif_conjecture_{i}(G): \n")
            f.write("   import networkx as nx\n")
            f.write(f"   from conjectures_refutation.input.planaires.conjecture_{i} import conjecture_{i}\n")
            f.write("   ...")
    elif 68 <= i <= 89:
        with open(f"verification_conjecture_{i}.py", "w", encoding="utf-8") as f:
            f.write(f"def verif_conjecture_{i}(G): \n")
            f.write("   import networkx as nx\n")
            f.write(f"   from conjectures_refutation.input.biparties.conjecture_{i} import conjecture_{i}\n")
            f.write("   ...")
    elif 90 <= i <= 102:
        with open(f"verification_conjecture_{i}.py", "w", encoding="utf-8") as f:
            f.write(f"def verif_conjecture_{i}(G): \n")
            f.write("   import networkx as nx\n")
            f.write(f"   from conjectures_refutation.input.sans_griffes.conjecture_{i} import conjecture_{i}\n")
            f.write("   ...")